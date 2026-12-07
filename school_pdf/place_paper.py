"""Approach the shared paper drop from supported grasp poses."""

import time


# Workspace limits for this tabletop layout, not the SDK's servo limits.
WORKSPACE = ((40, 150), (20, 105), (0, 70), (0, 110), (80, 100), (0, 180))
RELEASE_ANGLE = 80
RELEASE_POSE = (86, 34, 60, 67, 90)
STEP = 3
MOVE_MS = 200
SETTLE_S = .30
DIRECT_STEP = 10
DIRECT_MS_PER_DEGREE = 35
DIRECT_MIN_MOVE_MS = 180
DIRECT_SETTLE_MARGIN_S = .10
TIME_LIMIT_S = 65


def placement_mismatches(measured):
    return [(joint, measured[joint], low, high)
            for joint, (low, high) in enumerate(WORKSPACE, 1)
            if not low <= measured[joint] <= high]


def placement_waypoints(measured):
    # Raise and clear the wrist before swinging the base. Never reach back to
    # the old recording's grasp pose, or close the gripper during release.
    return (
        (2, max(60, measured[2])), (3, max(20, measured[3])),
        (4, min(76, measured[4])), (1, 88), (4, 68), (1, 86),
        (3, 60), (5, 90), (4, 67), (2, 34),
        (6, min(RELEASE_ANGLE, measured[6])),
    )


def direct_placement_waypoints(measured):
    base, shoulder, elbow, wrist, rotation = RELEASE_POSE
    # Clear the tabletop before swinging, then set the release pose once.
    return (
        (2, max(60, measured[2])), (3, max(20, measured[3])),
        (4, min(76, measured[4])), (1, base),
        (3, elbow), (4, wrist), (5, rotation), (2, shoulder),
        (6, min(RELEASE_ANGLE, measured[6])),
    )


def place_paper(collector, arm, pad, fd, *, direct=False):
    stop_at = time.monotonic() + TIME_LIMIT_S
    button = 10 if direct else 11
    recording = direct and collector.active

    def guard():
        active_session = collector.active if recording else collector.practicing
        if (time.monotonic() >= stop_at or collector.quit.is_set() or not active_session
                or collector.poll_input(fd, pad) or pad.stopped or pad.wanted()):
            raise RuntimeError('자동 놓기 중단 · 시간 초과, 입력 끊김, 정지 또는 수동 조작')
        with collector.lock:
            if collector.command or not all(
                    i in collector.frames and time.monotonic() - collector.frames[i][0] < 1
                    for i in (0, 1)):
                raise RuntimeError('자동 놓기 중단 · 화면 명령 또는 카메라 프레임 끊김')
        collector.require_input()

    guard()
    measured = collector.checked_angles(arm, recover=False)
    mismatches = placement_mismatches(measured)
    if mismatches:
        angles = ', '.join(f'{joint}번 {actual}° (허용 {low}~{high}°)'
                           for joint, actual, low, high in mismatches)
        collector.status['placement_status'] = f'{button}번 입력 확인 · 작업 범위 밖 · ' + angles
        collector.status['state'] = collector.status['placement_status']
        return
    if recording:
        collector.episode.meta['automatic_placement'] = {
            'state': 'running',
            'after_manual_step_count': collector.episode.meta['steps'],
            'after_manual_frame_count': collector.count,
            'start_angles': measured.copy(),
        }
    initial_grip = measured[6]
    collector.status['placement_status'] = f'{button}번 입력 확인 · 현재 자세에서 들어 올리는 중'
    collector.status['state'] = '자동 운반 중 · START로 정지'
    waypoints = direct_placement_waypoints(measured) if direct else placement_waypoints(measured)
    for joint, target in waypoints:
        stalls = 0
        if joint == 6:
            if any(abs(measured[i] - angle) > 3 for i, angle in enumerate(RELEASE_POSE, 1)):
                raise RuntimeError('자동 놓기 중단 · 집게를 열기 전 자세가 목표에서 벗어남')
            collector.status['state'] = '집게 여는 중 · START로 정지'
        tolerance = 1 if joint == 6 else 2
        direct_transport = direct and joint != 6
        step = DIRECT_STEP if direct_transport else STEP
        while abs(measured[joint] - target) > tolerance:
            guard()
            previous = measured
            delta = max(-step, min(step, target - measured[joint]))
            command = measured[joint] + delta
            duration = MOVE_MS
            if direct_transport:
                duration = max(DIRECT_MIN_MOVE_MS, abs(delta) * DIRECT_MS_PER_DEGREE)
            settle = duration / 1000 + DIRECT_SETTLE_MARGIN_S if direct_transport else SETTLE_S
            arm.Arm_serial_servo_write(joint, command, duration)
            deadline = time.monotonic() + settle
            while time.monotonic() < deadline:
                if collector.quit.wait(.05):
                    raise RuntimeError('자동 놓기 중단 · 수집기 종료')
                guard()
            measured = collector.checked_angles(arm, recover=False)
            if any(abs(measured[i] - previous[i]) > 3 for i in measured if i != joint):
                raise RuntimeError('자동 놓기 중단 · 명령하지 않은 관절이 움직임')
            if joint != 6 and abs(measured[6] - initial_grip) > 3:
                raise RuntimeError('자동 놓기 중단 · 운반 중 집게 각도가 바뀜')
            progress = (measured[joint] - previous[joint]) * (1 if delta > 0 else -1)
            if progress < 0 or abs(measured[joint] - command) > 3:
                raise RuntimeError(f'자동 놓기 중단 · {joint}번 관절 목표 이탈')
            stalls = 0 if progress else stalls + 1
            if stalls >= 2:
                raise RuntimeError(f'자동 놓기 중단 · {joint}번 관절 실측각 변화 없음')
    collector.following.reset()
    pad.ready = False
    collector.status['state'] = '집게 열기 완료 · 카메라에서 종이 위치 확인'
    collector.status['placement_status'] = collector.status['state']
    if recording:
        collector.episode.meta['automatic_placement'].update(
            state='completed', final_angles=measured.copy())
    return True


def run_placement_command(collector, arm, pad, fd, *, direct):
    episode = collector.episode if direct and collector.active else None
    try:
        completed = place_paper(collector, arm, pad, fd, direct=direct)
    except Exception as error:
        transfer = episode.meta.get('automatic_placement') if episode else None
        if transfer is not None:
            transfer.update(state='interrupted', reason=str(error))
        raise
    if completed and episode is not None:
        collector.finish('자동 놓기 완료 · 저장 완료 · 실제 결과를 표시하세요')
