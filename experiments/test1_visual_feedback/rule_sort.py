"""Operator-annotated Test1 sorting with fixed grasp rules and material priority."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

import cv2
import numpy as np

from paper_waypoints import HOME
import test1_auto as auto
from test1_auto import (
    APPROACH_JAW, COLORS, GRASP_HISTORY, HOVER, NOMINAL_PLANE, REF_DEPTH,
    Rig, Runner, STOP, Stop, finger_change_point, project,
)
from test1_live_sort import verify_transfer
from test1_metric_plan import camera_point
from test1_scene import destinations


GRIP = {"paper": 117, "vinyl": 160, "plastic": 124}
BOTTLE_EXTERIOR_WRIST = 65
MOTION_REVIEWS = {"demo", "home", "wrist_center", "prestart", "descent", "preclose", "wide_close", "lift", "carry", "before_release"}
SETTLED_MOTION_REVIEWS = {"demo", "descent", "preclose", "carry", "before_release"}


# Joints 1–5 target the surveyed pads. Joint 6 retains the grasp command until release.
# The red waypoint includes the correction from verified contact at (584, 296).
FIXED_DROPS = {
    "paper": (((86, 21, 64, 70, 90),), 40),
    "vinyl": (((32, 63, 24, 58, 90),), HOME[5]),
    "plastic": (((151, 58, 30, 64, 91), (151, 56, 30, 64, 91)), 60),
}


def placement_poses(material, grip, *, blue_right=False):
    joints, opening = FIXED_DROPS[material]
    if material == "paper" and blue_right:
        joints = ((83, 21, 64, 70, 90),)
    return [[*q, grip] for q in joints] + [[*joints[-1], opening]]


def review_scene_delta(reviewed, current, *, overhead=False):
    """Measure coherent color changes after compensating for camera exposure."""
    reference, latest = (
        cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32) for image in (reviewed, current)
    )
    # Compensate only uniform exposure drift. Percentile contrast ratios
    # flicker when the blue pad straddles the lower percentile cutoff.
    diff = latest - reference
    delta = diff - np.clip(np.median(diff[::8, ::8], axis=(0, 1)), -12, 12)
    mask = (np.abs(delta).max(axis=2) > 28).astype(np.uint8)
    if overhead and mask.shape==(480,640):
        # Outside the upper left edge of the registered board, well above the blue pad.
        cv2.fillConvexPoly(mask,np.int32([[0,0],[150,0],[0,50]]),0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    largest = int(components[1:, cv2.CC_STAT_AREA].max(initial=0))
    changed = int(mask.sum())
    return {"largest_px": largest, "changed_px": changed, "changed": largest > 120 or changed > 550}


def valid_scene_pixel(point):
    return (isinstance(point, list) and len(point) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in point)
            and 16 <= point[0] < 624 and 16 <= point[1] < 464)


def bottle_rim_shift(reference, current, pixel):
    """Return a displacement only when two patch sizes agree on the observed rim."""
    x, y = (round(v) for v in pixel)
    margin = 16
    shifts = []
    for radius in (12, 16):
        extent = radius + margin
        template = reference[y-radius:y+radius+1, x-radius:x+radius+1]
        search = current[y-extent:y+extent+1, x-extent:x+extent+1]
        if template.shape != (2*radius+1,)*2 or search.shape != (2*extent+1,)*2:
            return None
        _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
        shift = np.asarray(location) - margin
        if not np.isfinite(score) or score < .82 or np.any(np.abs(shift) == margin):
            return None
        shifts.append(shift)
    if np.linalg.norm(shifts[0] - shifts[1]) > 3:
        return None
    return np.mean(shifts, axis=0)


def vinyl_source_scores(reference, current, pixel):
    """Compare the previously reviewed vinyl patch only at its original pickup."""
    x, y = (round(v) for v in pixel)
    margin = 4
    results = []
    for radius in (14, 22):
        extent = radius + margin
        template = reference[y-radius:y+radius+1, x-radius:x+radius+1]
        search = current[y-extent:y+extent+1, x-extent:x+extent+1]
        width = 2*radius + 1
        if template.shape != (width, width) or search.shape != (2*extent+1,)*2 or template.std() < 18:
            return None
        _, luma, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
        if max(abs(u-margin), abs(v-margin)) > 3:
            return None
        sample = search[v:v+width, u:u+width]
        edge = [cv2.Laplacian(cv2.GaussianBlur(patch, (3, 3), 0).astype(np.float32), cv2.CV_32F)
                for patch in (template, sample)]
        if min(layer.std() for layer in edge) < 1:
            return None
        structure = float(np.corrcoef(edge[0].ravel(), edge[1].ravel())[0, 1])
        results.append((float(luma), structure))
    return results


def vinyl_still_at_source(samples):
    return len(samples) == 3 and all(scores is not None and all(
        luma >= .90 and structure >= .60 for luma, structure in scores
    ) for scores in samples)


def paper_lift_evidence(before, after, pickup, jaw_resistance, commanded, elevated):
    """Report the paper source and jaw feedback without treating occlusion as lift evidence."""
    result = {"jaw_resistance_at_close": bool(jaw_resistance),
              "elevated_jaw_error_deg": abs(commanded - elevated),
              "source_scores": [], "source_visible": False, "stop_before_carry": False}
    if after is None:
        return result
    reference, current = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (before, after)]
    x, y = (round(v) for v in pickup)
    for radius in (13, 19):
        width = 2*radius + 1
        extent = radius + 4
        template = reference[y-radius:y+radius+1, x-radius:x+radius+1]
        search = current[y-extent:y+extent+1, x-extent:x+extent+1]
        if template.shape != (width, width) or search.shape != (2*extent+1,)*2 or template.std() < 10:
            return result
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
        darkness = float(np.mean(search[v:v+width, u:u+width] < 80))
        result["source_scores"].append({"correlation": round(score, 3), "dark_fraction": round(darkness, 3)})
    result["source_visible"] = all(r["correlation"] >= .72 and r["dark_fraction"] < .15
                                   for r in result["source_scores"])
    result["stop_before_carry"] = (result["source_visible"] and not jaw_resistance
                                   and result["elevated_jaw_error_deg"] < 3)
    return result


def reverse_open_path(trace, current, finger_gap):
    if not trace or current[5] > APPROACH_JAW + 2:
        raise Stop("Open-grip return requires recorded movement with the jaw still open")
    if max(abs(a-b) for a, b in zip(trace[-1][:5], current[:5])) > 2:
        raise Stop("The arm moved away from the recorded approach")
    path = []
    previous = current
    targets = [[*saved[:5], current[5]] for saved in reversed(trace)]
    if trace[0][5] > APPROACH_JAW + 2:
        raise Stop("The original start pose did not have an open jaw")
    targets.append(list(trace[0]))
    for target in targets:
        if previous == target:
            continue
        span = int(max(abs(a-b) for a, b in zip(previous, target)))
        joint_span = max(abs(a-b) for a, b in zip(previous[:5], target[:5]))
        if joint_span > 8 or min(finger_gap(q) for q in np.linspace(previous, target, span + 1)) < 6:
            raise Stop("A recorded approach segment no longer meets the return clearance")
        path.append(target)
        previous = target
    return path


def checked_home_path(current, finger_gap, minimum=18):
    """Check the complete board clearance before folding and then turning home."""
    waypoints = [[current[0], *HOME[1:]], HOME]
    segment_gaps = []
    start = current
    for target in waypoints:
        span = max(abs(a-b) for a, b in zip(start, target))
        gap = min(finger_gap(q) for q in np.linspace(start, target, max(1, int(span)) + 1))
        if gap < minimum:
            raise Stop(f"Return path would reduce the modeled board clearance to {gap:.1f} mm")
        segment_gaps.append(gap)
        start = target
    return waypoints, segment_gaps


class FrameStream:
    """Own the CSI camera for the trial and index every decoded frame."""
    def __init__(self, out, reference, pickup, pad, wrist=False):
        self.out = out
        self.wrist = wrist
        self.condition = threading.Condition()
        self.latest = None
        self.last_frame_at = 0.
        self.motion = None
        self.index = 0
        self.phase = "startup"
        self.error = None
        self.reference = cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)
        self.track_regions(pickup, pad)

    def track_regions(self, pickup, pad):
        source = self.region(pickup, 19)
        destination = self.region(pad, 22)
        ref_pad = self.reference[destination]
        mask = (ref_pad[:, :, 1] > 85) & (ref_pad[:, :, 2] > 40)
        # The capture thread must see one consistent pair throughout a frame.
        self.regions = source, destination, mask

    @staticmethod
    def region(point, radius):
        x, y = (round(v) for v in point)
        return np.s_[max(0, y-radius):min(480, y+radius+1), max(0, x-radius):min(640, x+radius+1)]

    def __enter__(self):
        self.start = time.monotonic()
        command = ["rpicam-vid", "-n", "-t", "0", "--width", "640", "--height", "480",
                   "--codec", "mjpeg", "--framerate", "15", "--flush", "-o", "-"]
        if self.wrist:
            devices = sorted(Path("/dev/v4l/by-id").glob("*Sonix*video-index0"))
            if len(devices) != 1:
                raise Stop("Wrist camera is missing or ambiguous")
            command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "v4l2", "-video_size", "640x480",
                       "-framerate", "15", "-i", str(devices[0]), "-f", "image2pipe", "-c:v", "mjpeg", "-"]
        self.camera = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        if self.camera.poll() is None:
            self.camera.send_signal(signal.SIGINT)
            try:
                self.camera.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.camera.kill()
                self.camera.wait()
        self.thread.join(timeout=4)
        self.camera.stdout.close()

    def read(self):
        buffer = bytearray()
        offset = 0
        try:
            with (self.out / "frames.mjpeg").open("wb") as video, (self.out / "frames.jsonl").open("w", buffering=1) as log:
                while chunk := self.camera.stdout.read1(65536):
                    buffer.extend(chunk)
                    while True:
                        start = buffer.find(b"\xff\xd8")
                        if start < 0:
                            del buffer[:-1]
                            break
                        end = buffer.find(b"\xff\xd9", start+2)
                        if end < 0:
                            del buffer[:start]
                            break
                        received = time.monotonic()
                        motion = self.motion
                        jpg = bytes(buffer[start:end+2])
                        del buffer[:end+2]
                        image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                        if image is None or image.shape[:2] != (480, 640):
                            continue
                        if self.wrist:
                            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                            metrics = {"sharpness": round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 2),
                                       "mean_luma": round(float(gray.mean()), 2)}
                        else:
                            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                            src, destination, pad_mask = self.regions
                            pickup_change = float(np.mean(cv2.absdiff(hsv[src], self.reference[src]).max(axis=2) > 25))
                            pad = hsv[destination]
                            hue = np.abs(pad[:, :, 0].astype(int) - self.reference[destination][:, :, 0])
                            pad_change = float(np.mean(((pad[:, :, 1] < 65) | (np.minimum(hue, 180-hue) > 12))[pad_mask])) if np.any(pad_mask) else None
                            metrics = {"pickup_change": pickup_change, "pad_change": pad_change}
                        video.write(jpg)
                        with self.condition:
                            self.index += 1
                            log.write(json.dumps({"frame": self.index, "t": round(time.monotonic()-self.start, 4),
                                                  "phase": self.phase, "offset": offset, "bytes": len(jpg),
                                                  "monotonic_ns": round(received*1e9), "motion":motion, **metrics})+"\n")
                            self.latest = (image, jpg, self.index)
                            self.last_frame_at = received
                            offset += len(jpg)
                            self.condition.notify_all()
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.condition.notify_all()

    def fresh(self):
        with self.condition:
            previous = self.index
            if not self.condition.wait_for(lambda: self.index > previous or self.error is not None, timeout=5):
                raise Stop("CSI stream did not provide a fresh frame")
            if self.error is not None:
                raise Stop(f"CSI frame stream failed: {self.error}")
            return self.latest

    def capture(self, path):
        image, jpg, self.saved_index = self.fresh()
        path.write_bytes(jpg)
        return image.copy()


def transit_duration(ms, tag, gap):
    """Shorten ordinary elevated transit steps only. Preserve slow retries."""
    transit = tag in ("observation_yaw", "observation_raise", "yaw_to_target") or tag.endswith(
        ("_raise_for_transfer", "_turn_above_board", "_pad_transit", "_return_body", "_return_yaw"))
    if transit and 250 <= ms < 400 and gap >= 60:
        return max(220, round(.8 * ms))
    return ms


class TransitRig(Rig):
    """Use a shorter settling interval only on elevated, bounded segments."""
    fast_segment = False

    def write(self, q, ms):
        if not self.fast_segment:
            return super().write(q, ms)
        self.arm.Arm_serial_servo_write6_array([int(v) for v in q], int(ms))
        time.sleep(ms / 1000 + .05)


class RuleRunner(Runner):
    transit_tag = ""
    def log(self, event, **data):
        if event == "grip":
            data["resisted_on_first_contact"] = data["resisted"]
            data["resisted"] = abs(data["commanded"] - data["measured"][5]) >= 3
            self.final_grip_resistance = data["resisted"]
        if hasattr(self, "stream"):
            # Attach the last readback and the in-flight command to the camera index.
            if event=="command" and getattr(self.stream,"motion",None):
                self.stream.motion=dict(q=self.stream.motion["q"],goal=list(map(int,data["target"])),
                                        ns=time.monotonic_ns(),ms=int(data["duration_ms"]))
            elif event in ("start","feedback","empty_home_plan","moved","descended"):
                self.stream.motion=dict(q=list(map(int,data["joints"] if event=="start" else data["measured"])))
            self.stream.phase = f"{event}:{data.get('phase', data.get('tag', ''))}"
            data["camera_frame"] = self.stream.index
        if hasattr(self, "wrist"):
            self.wrist.phase = f"{event}:{data.get('phase', data.get('tag', ''))}"
            data["wrist_frame"] = self.wrist.index
        super().log(event, **data)

    def frame(self, tag):
        image, filename = super().frame(tag)
        if hasattr(self, "wrist"):
            self.wrist.capture(self.wrist.out / filename)
            self.frames_by_name[filename] = [self.stream.saved_index, self.wrist.saved_index]
        return image, filename

    frames_by_name = None
    active_grasp = None
    active_pickup = None
    jaw_authorized = False
    visual_shift = None
    open_trace = None

    def visual_gate(self, phase, frame, *, stopped=False, **context):
        revision = STOP.stat().st_mtime_ns if stopped and STOP.is_file() else None

        def check_marker():
            try:
                current = STOP.stat().st_mtime_ns
            except FileNotFoundError:
                current = None
            if current != revision or stopped != (current is not None):
                raise Stop(f"{phase}: the stop marker changed during visual review")

        if phase in SETTLED_MOTION_REVIEWS:
            # Keep the immediate frame in the recording, and review the pair after servo settling.
            if phase in {"demo", "carry", "before_release"}:
                # Let a swinging load settle before sending the pair to the Mac.
                # The independent post-review check below is still mandatory.
                time.sleep(.65)
                previous = (self.stream.fresh()[0], self.wrist.fresh()[0])
                for _ in range(4):
                    check_marker()
                    time.sleep(.25)
                    current = (self.stream.fresh()[0], self.wrist.fresh()[0])
                    if not any(review_scene_delta(a, b)["changed"] for a, b in zip(previous, current)):
                        break
                    previous = current
            else:
                time.sleep(1)
            check_marker()
            _, frame = self.frame(f"{phase}_settled")

        return_only = False
        for attempt in range(3):
            review = self.out / f"review-{frame}.json"
            overhead, wrist = self.frames_by_name[frame]
            self.log("visual_review", phase=phase, frame=frame, response=review.name, capture_attempt=attempt+1,
                     overhead_image_index=overhead, wrist_image_index=wrist, **context)
            expires = min(self.deadline, time.monotonic() + 60)
            while time.monotonic() < expires:
                check_marker()
                decision = load(review) if review.is_file() else {}
                action = decision.get("action")
                if action in {"proceed", "adjust", "stop", "recapture"}:
                    break
                time.sleep(.25)
            else:
                check_marker()
                reason = "visual review timed out" if stopped else "no visual decision before timeout"
                raise Stop(f"{phase}: {reason}")

            if action == "recapture":
                check_marker()
                if (attempt>=2 or phase not in ("descent","preclose") or return_only
                        or context.get("return_only") or context.get("retreat_requested")):
                    raise Stop("Invalid request to repeat camera measurement")
                pose=self.rig.read()
                if not 27<=pose[5]<=42 or max(abs(a-b) for a,b in zip(context["measured"],pose))>2:
                    raise Stop("Open pose changed during camera measurement")
                originals=[cv2.imread(str(folder/frame)) for folder in (self.out,self.wrist.out)]
                for retry in range(4):
                    check_marker()
                    time.sleep(.18)
                    fresh,next_frame=self.frame(f"{phase}_recapture")
                    photos=[fresh,cv2.imread(str(self.wrist.out/next_frame))]
                    if any(im is None for im in originals+photos):
                        raise Stop("재촬영 영상 수신 실패")
                    changes=[review_scene_delta(a,b,overhead=i==0) for i,(a,b) in enumerate(zip(originals,photos))]
                    if not any(c["changed"] for c in changes):
                        break
                    self.log("scene_settling",phase=phase,overhead=changes[0],wrist=changes[1])
                else:
                    raise Stop("재촬영 후에도 장면 변화 지속 · 상부 %dpx / 손목 %dpx" %
                               tuple(c["largest_px"] for c in changes))
                check_marker()
                if max(abs(a-b) for a,b in zip(pose,self.rig.read()))>2:
                    raise Stop("재촬영 중 관절 위치 변화")
                self.log("recapture",phase=phase,frame=next_frame,previous=frame,measured=pose)
                context["measured"]=pose
                frame=next_frame
                continue
            open_return = (phase in {"descent", "preclose", "wrist_center"} and action == "stop"
                           and decision.get("clear_for_open_return") is True)
            if return_only and action != "stop":
                raise Stop(f"{phase}: the refreshed review can only authorize an open-grip return")
            if open_return or (phase in MOTION_REVIEWS and action in {"proceed", "adjust"}):
                current, current_frame = self.frame(f"{phase}_approval_check")
                viewed = cv2.imread(str(self.out / frame))
                viewed_wrist = cv2.imread(str(self.wrist.out / frame))
                current_wrist = cv2.imread(str(self.wrist.out / current_frame))
                if any(image is None for image in (viewed, viewed_wrist, current_wrist)):
                    raise Stop(f"{phase}: the paired review images could not be read")
                changes = {"overhead": review_scene_delta(viewed, current, overhead=True),
                           "wrist": review_scene_delta(viewed_wrist, current_wrist)}
                check_marker()
                if time.monotonic() >= self.deadline:
                    raise Stop(f"{phase}: the trial deadline expired during image verification")
                self.log("visual_scene_check", phase=phase, frame=frame, recheck=current_frame,
                         changes=changes, checked_indices=self.frames_by_name[current_frame])
                if any(result["changed"] for result in changes.values()):
                    if attempt == 2:
                        raise Stop(f"{phase}: the scene changed after visual review")
                    if phase == "wrist_center":
                        raise Stop("병목 정렬 중 카메라 영상 변화")
                    frame = current_frame
                    if phase == "lift":
                        context["lift_recheck"] = self.rig.read()
                    elif phase == "before_release":
                        context["measured"] = self.rig.read()
                    if open_return:
                        return_only = True
                        context["return_only"] = True
                    continue

            check_marker()
            self.log("visual_decision", phase=phase, frame=frame, **decision)
            if open_return:
                self.return_open_grip()
            return {**decision, "reviewed_frame": frame}

    def trace_left_hover(self, pixel, xy, measured, baseline):
        """One surveyed standing bottle. Open jaws only, retaining neutral wrist roll."""
        if (math.dist(pixel, [69,368.5]) > 1 or math.dist(xy, [140.56,156.19]) > .1
                or abs(measured[0]-126)>1 or not 133<=measured[1]<=138
                or max(map(abs, measured[2:4]))>2 or abs(measured[4]-89)>1
                or not 28<=measured[5]<=32 or self.jaw_authorized):
            raise Stop("Outside the surveyed left observation")
        goal = [128,108,23,0,90,30]
        path = np.rint(np.linspace(measured, goal, 16)[1:]).astype(int).tolist()
        if min(map(self.finger_gap, path)) < 88:
            raise Stop("Low observation path")
        def gray(image):
            return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5,5), 0)
        ref = gray(baseline)
        for index, target in enumerate(path):
            if index in (0, 10):
                _, frame = self.frame("open_view")
                review = self.visual_gate("descent", frame, material="plastic",
                                          measured=self.rig.read(), proposed=goal, observation_only=True)
                if review["action"] != "proceed":
                    raise Stop("Open observation declined")
            actual = self.goto(target, min_gap=88, chunk=3, tag="open_view")
            time.sleep(.25)
            photo, frame = self.frame("left_trace")
            current = gray(photo)
            shifts = []
            for x,y in ((145,357),(148,386)):
                patch = ref[y-10:y+11,x-10:x+11]
                region = current[y-24:y+25,x-24:x+25]
                _, score, _, (u,v) = cv2.minMaxLoc(cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED))
                shifts.append([u-14,v-14,round(score,4)])
            self.log("left_trace", frame=frame, measured=actual, shifts=shifts)
            if (not self.open_trace or actual[5]>32 or self.finger_gap(actual)<88
                    or any(s<.88 or math.hypot(x,y)>=3 for x,y,s in shifts)
                    or math.dist(shifts[0][:2],shifts[1][:2])>2):
                raise Stop("Open observation lost tracking")
        _, frame = self.frame("hover_end")
        review = self.visual_gate("descent", frame, material="plastic", measured=self.rig.read(),
                                  observation_only=True, next_motion="reverse_open_path")
        if review["action"] != "proceed":
            raise Stop("End of open observation")

    def wrist_observation(self, pixel, xy, reference, *, observation_only=False, trace_left=False):
        """Supervised observation only. Do not equate the optical axis with the jaw axis."""
        q = self.rig.read()
        if max(abs(a-b) for a, b in zip(q, HOME)) > 3 or q[5] > 32:
            raise Stop("Wrist observation requires the open home pose")
        angle = 90 + math.degrees(math.atan2(xy[1], xy[0]))
        start = round(angle - 13)
        # One extra mm for a dedicated open-jaw measurement only.
        radius_limit = 211 if observation_only else 210
        if not 119 <= start <= 132 or not 195 <= math.hypot(*xy) <= radius_limit:
            raise Stop("Outside the measured wrist observation region")
        self.goto([start, *q[1:]], min_gap=88, chunk=4, tag="observation_yaw")
        for shoulder in (144, 139, 134):
            self.goto([start, shoulder, *q[2:]], min_gap=88, chunk=4, tag="observation_raise")
        last_shoulder_request = None
        for attempt in range(3):
            time.sleep(.6)
            _, first = self.frame("wrist_sample")
            _, middle = self.frame("wrist_middle")
            current, second = self.frame("wrist_check")
            if not same_patch(reference, current, pixel):
                raise Stop("Bottle changed during observation")
            measured = self.rig.read()
            decision = self.visual_gate("wrist_center", second, material="plastic", measured=measured,
                                        wrist_pair=[first, second], wrist_middle=middle, pickup_px=pixel)
            if decision["action"] == "stop":
                raise Stop("Wrist observation declined")
            center = decision.get("center")
            if not valid_scene_pixel(center) or decision.get("frame_id") != second:
                raise Stop("Missing or stale wrist measurement")
            error = np.subtract([319.5, 239.5], center)
            if decision["action"] == "proceed" and abs(error[0]) <= 10 and abs(error[1]) <= 12:
                # One elevated calibration point. Reject disagreements rather than
                # extrapolating a jaw pose from a camera-only measurement.
                observed_yaw = measured[0] + (error[0]-.9*error[1]/14)/21 + 12.2
                self.log("wrist_centered", frame=second, center=center, measured=measured,
                         wrist_yaw_deg=observed_yaw, overhead_yaw_deg=angle, observed_offset_deg=angle-measured[0])
                if trace_left and observation_only and abs(observed_yaw-angle) <= 1.5:
                    self.trace_left_hover(pixel, xy, measured, current)
                self.return_open_grip()
                self.open_trace = [self.rig.read()]
                if abs(observed_yaw-angle) > 1.5:
                    raise Stop("Wrist and overhead estimates disagree")
                if abs(measured[1]-135) > 2 or math.hypot(*xy) > 210:
                    if not observation_only:
                        raise Stop("View outside calibrated grasp region")
                    self.log("observation_only", grasp_calibrated=False, measured=measured,
                             reason="Centered outside grasp calibration")
                return
            if decision["action"] != "adjust" or attempt == 2:
                raise Stop("Wrist observation not centered")
            shoulder = error[1]/14
            yaw = (error[0]-.9*shoulder)/21
            step = np.rint(np.clip([yaw, shoulder], -3, 3)).astype(int)
            if not np.any(step):
                raise Stop("Correction below measurable servo resolution")
            # Increasing yaw fell short by one degree during the field calibration.
            goal = [measured[0]+int(step[0])+int(step[0]>0), measured[1]+int(step[1]), *measured[2:]]
            # Only compensate a repeated shortfall, within the same measured region.
            if last_shoulder_request == goal[1] and goal[1] == measured[1] - 1:
                goal[1] -= 1
            last_shoulder_request = goal[1]
            if not (119 <= goal[0] <= 132 and 130 <= goal[1] <= 140):
                raise Stop("Correction would leave the surveyed wrist region")
            self.goto(goal, min_gap=88, chunk=2, tag="wrist_adjust")

    def return_open_grip(self):
        if STOP.exists() or self.jaw_authorized:
            raise Stop("Open-grip return must begin before closing and with motion still enabled")
        path = reverse_open_path(self.open_trace, self.rig.read(), self.finger_gap)
        self.open_trace = None
        self.log("open_return_start", waypoints=len(path))
        for target in path:
            measured = self.write(target, 330)
            if max(abs(a-b) for a, b in zip(target, measured)) > 3:
                raise Stop("The arm did not follow its recorded open-grip return")
        self.log("open_return_complete", measured=self.rig.read())

    def home(self, tag="home"):
        waypoints, clearances = checked_home_path(self.rig.read(), self.finger_gap)
        self.log("checked_home", tag=tag, targets=waypoints, clearance_mm=clearances)
        for target, gap, suffix in zip(waypoints, clearances, ("_body", "_yaw")):
            chunk = 8 if tag.endswith("_return") and gap >= 60 else 6
            measured = self.goto(target, min_gap=18, chunk=chunk, tag=tag + suffix)
        return measured

    def confirm_close(self, target):
        material = self.active_grasp
        for attempt in range(3):
            q = self.rig.read()
            _, frame = self.frame(f"{material}_preclose_{attempt}")
            full_close_gap = self.finger_gap([*q[:5], 175])
            decision = self.visual_gate("preclose", frame, measured=q, material=material,
                                        full_close_gap_mm=round(full_close_gap, 1),
                                        requires_exterior_sides=material == "plastic")
            if decision["action"] == "proceed":
                if material == "plastic" and decision.get("exterior_sides_confirmed") is not True:
                    raise Stop("Bottle neck exterior is not visibly flanked by both fingers")
                minimum = min(self.finger_gap([*q[:5], j]) for j in range(q[5], 176))
                if minimum < 6:
                    raise Stop(f"{material}: insufficient clearance across jaw stroke ({minimum:.1f} mm)")
                self.closure_reference = self.stream.fresh()[0].copy()
                self.check_registration()
                if material == "plastic":
                    q = self.bottle_wide_close(q, self.active_pickup)
                return [*q[:5], target[5]]
            if decision["action"] != "adjust" or attempt == 2:
                raise Stop(f"{material}: fingers and object were not aligned")
            current = np.array(self.arm.measure(q)["gripping_point_mm"])
            src = camera_point(decision["fingers"], current[2], self.cam)
            dst = camera_point(decision["pickup"], current[2], self.cam)
            shift = np.subtract(dst, src)
            length = np.linalg.norm(shift[:2])
            if not np.isfinite(length) or length < 2:
                raise Stop("Invalid visual alignment delta")
            shift *= min(1., 20. / length)
            leveled = current + shift
            for lift_mm in (0, 4, 8, 12, 16):
                raised = leveled + [0., 0., lift_mm]
                try:
                    adjusted = self.ik(raised, q, APPROACH_JAW)
                except ValueError:
                    continue
                if self.finger_gap([*adjusted[:5], 175]) >= 6:
                    break
            else:
                raise Stop("No adjusted pose has enough clearance to close")
            self.log("visual_target", material=material, shift_mm=shift.round(1),
                     raised_mm=lift_mm, planned_joints=adjusted)
            above = np.array([0., 0., max(32., lift_mm + 22.)])
            retract = self.ik(current + above, q, APPROACH_JAW)
            cross = self.ik(current + above + shift, retract, APPROACH_JAW)
            self.goto(retract, min_gap=18, chunk=3, tag="visual_retract")
            self.goto(cross, min_gap=40, chunk=3, tag="visual_align_above")
            self.descend_joints(self.rig.read(), adjusted, tag="visual_lower",
                               max_step=1., fine_below=self.canvas((current + shift)[:2]) + 10)
            self.visual_shift = shift if self.visual_shift is None else self.visual_shift + shift
        raise Stop("Visual alignment limit reached")

    def bottle_wide_close(self, joints, pickup):
        """Watch the rim between short increments of the wide closing stroke."""
        initial, _, frame_index = self.stream.fresh()
        reference = cv2.cvtColor(initial, cv2.COLOR_BGR2GRAY)
        current = joints
        for jaw in range(joints[5], 95, 12):
            step = min(jaw + 12, 95)
            current = self.write([*current[:5], step], 300)
            shifts = []
            for _ in range(3):
                image, _, last_frame = self.stream.fresh()
                shift = bottle_rim_shift(reference, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), pickup)
                shifts.append(None if shift is None else shift.tolist())
            self.log("bottle_rim_watch", material="plastic", frame_start=frame_index,
                     frame_end=last_frame, jaw=step, rim_shifts_px=shifts)
            if all(s is not None and np.linalg.norm(s) >= 5 for s in shifts):
                _, frame = self.frame("plastic_wide_displaced")
                self.log("approach_guard", material="plastic", phase="wide_close", frame=frame,
                         reason="Persistent rim displacement during the wide stroke")
                raise Stop("The bottle rim shifted before the pinch")
            if any(s is None or np.linalg.norm(s) >= 5 for s in shifts):
                _, frame = self.frame("plastic_wide_uncertain")
                review = self.visual_gate("wide_close", frame, measured=current, material="plastic")
                if review["action"] != "proceed":
                    raise Stop("The bottle rim was obscured or moved during the wide stroke")
        return current

    fixed_hold = None

    def fixed_move(self, goal, *, min_gap, tag):
        """Keep grip setpoint through the surveyed route, slowing near the pad."""
        start = self.rig.read()
        span = max(abs(a-b) for a,b in zip(start[:5], goal[:5]))
        held = [*start[:5], goal[5]]
        path = np.rint(np.linspace(held, goal, span+1)).astype(int).tolist()
        clearance = min(self.finger_gap(q) for q in [start, *path])
        if not np.isfinite(clearance) or clearance < min_gap:
            raise Stop(f"{tag}: insufficient clearance on fixed route")
        self.fixed_hold = (goal[5], min_gap)
        try:
            if tag.endswith("_place"):
                # The last few degrees are where the vinyl slipped in trial hpd5w3.
                tail = 12
                if span > tail:
                    self.goto(path[-tail-1], min_gap=min_gap, chunk=8,
                              tag=tag.removesuffix("_place") + "_pad_transit")
                chunk = 3 if tag == "vinyl_place" else 6
            else:
                chunk = 8 if clearance >= 60 else 6
            return self.goto(goal, min_gap=min_gap, chunk=chunk, tag=tag)
        finally:
            self.fixed_hold = None

    def goto(self, goal, *args, **kwargs):
        if self.visual_shift is not None and kwargs.get("tag") == f"{self.active_grasp}_lift":
            xyz = np.array(self.arm.measure(goal)["gripping_point_mm"])
            goal = self.ik(xyz + self.visual_shift, self.rig.read(), goal[5])
        if kwargs.get("tag") == "yaw_to_target":
            start = self.rig.read()
            if max(abs(a-b) for a,b in zip(start[1:], HOME[1:])) > 4:
                raise Stop("Target yaw must start folded")
            checked = np.linspace(start, goal, abs(int(start[0]-goal[0]))+2)
            if not all(self.finger_gap(q) >= 60 for q in checked):
                raise Stop("Insufficient clearance for target yaw")
            kwargs.update(chunk=8, min_gap=60)
        previous = self.transit_tag
        self.transit_tag = kwargs.get("tag", "")
        try:
            return super().goto(goal, *args, **kwargs)
        finally:
            self.transit_tag = previous

    def grasp(self, name, pixel, pickup_xy=None):
        self.active_grasp = name
        self.active_pickup = pixel
        self.jaw_authorized = False
        self.visual_shift = None
        self.final_grip_resistance = False
        original_tip_height = auto.CLOSED_TIP_MM
        original_seeds = GRASP_HISTORY[name]
        if name == "paper":
            auto.CLOSED_TIP_MM = 10 if getattr(self,'sort3_model','73')=='57' else 12
        elif name == "vinyl":
            auto.CLOSED_TIP_MM = {'57':10,'18':6}.get(getattr(self,'sort3_model','73'),11)
            if self.vinyl_side_view(self.target_xyz(name,pixel,np.zeros(2))[0]):
                GRASP_HISTORY[name]=[[*pose[:4],145] for pose in original_seeds]
            self.log("grasp_strategy", material=name, target="raised_vinyl_knot",
                     pixel=pixel, reviewed_pickup_xy=pickup_xy)
        elif name == "plastic":
            auto.CLOSED_TIP_MM = 24
            GRASP_HISTORY[name] = [[*pose[:4], BOTTLE_EXTERIOR_WRIST] for pose in original_seeds]
            self.log("grasp_strategy", material=name, target="neck_exterior",
                     wrist=BOTTLE_EXTERIOR_WRIST, pixel=pixel)
        try:
            measured, grip, lift, _ = super().grasp(name, pixel, xy_override=pickup_xy)
            return measured, grip, lift, self.final_grip_resistance
        finally:
            auto.CLOSED_TIP_MM = original_tip_height
            GRASP_HISTORY[name] = original_seeds
            self.closure_reference = None
            self.active_grasp = None
            self.active_pickup = None

    closure_reference = None

    def check_registration(self):
        photo, _, index = self.stream.fresh()
        delta = board_offsets(self.closure_reference, photo)
        self.log("closure_registration", offsets=delta, frame_index=index)
        check_board_offsets(delta)

    def write(self, target, ms):
        # Servo feedback under load must not become an intermediate opening command.
        if self.fixed_hold is not None:
            grip, floor = self.fixed_hold
            target = [*target[:5], grip]
            if not self.finger_gap(target) >= floor:
                raise Stop("Fixed transit below clearance limit")
        elif getattr(self, "neck_hold", None) is not None and self.transit_tag in {
            "plastic_lift", "plastic_raise_for_transfer", "plastic_turn_above_board", "plastic_place"
        }:
            target = [*target[:5], self.neck_hold]
        if self.active_grasp and target[5] >= GRIP[self.active_grasp]:
            current = self.rig.read()
            if not self.jaw_authorized:
                target = self.confirm_close(target)
                self.jaw_authorized = True
            elif max(abs(a-b) for a,b in zip(target[:5], current[:5])) <= 2:
                target = [*current[:5], target[5]]
        if self.closure_reference is not None and self.finger_gap(target) < 6:
            raise Stop("Insufficient modeled clearance during closure or lift")
        if self.active_grasp and self.finger_gap(target) < 3:
            raise Stop(f"{self.active_grasp}: commanded fingers fall below the 3 mm modeled floor")
        if any(stream.error is not None or time.monotonic() - stream.last_frame_at > .8
               for stream in (self.stream, self.wrist)):
            raise Stop("Overhead or wrist stream is stale; refusing motor command")
        pair = (self.stream.index, self.wrist.index)
        previous = getattr(self, "_command_pair", None)
        if previous and any(new <= old for new,old in zip(pair, previous)):
            raise Stop("No new overhead or wrist frame since preceding motor command")
        self._command_pair = pair
        if self.transit_tag == 'probe_reopen':
            ms = max(420, ms)
        original_ms = ms
        if self.transit_tag:
            ms = transit_duration(ms, self.transit_tag, self.finger_gap(target))
        fast = False
        if isinstance(self.rig, TransitRig) and original_ms < 400 and (
                self.transit_tag in ("empty_home","yaw_to_target","hover0","hover1","hover_fixed")
                or self.transit_tag.endswith(("_raise_for_transfer","_turn_above_board",
                                              "_pad_transit","_return_body","_return_yaw"))):
            start = self.rig.read()
            span = max(abs(a-b) for a,b in zip(start[:5],target[:5]))
            fast = (0 < span <= 8 and all(self.finger_gap(q)>=60
                                        for q in np.linspace(start,target,span+1)))
            if fast:
                ms = min(ms, max(200, 31*span))
        self.log("command", target=target, duration_ms=ms, nominal_ms=original_ms,
                 elevated_transit=fast)
        if fast:
            self.rig.fast_segment = True
        try:
            measured = super().write(target, ms)
        finally:
            if fast:
                self.rig.fast_segment = False
        self.log("feedback", measured=measured)
        if self.fixed_hold is not None and not self.finger_gap(measured) >= self.fixed_hold[1]:
            raise Stop("Measured clearance below fixed transit limit")
        if self.closure_reference is not None:
            if self.finger_gap(measured) < 6:
                raise Stop("Measured clearance below grasp margin")
            self.check_registration()
        if self.transit_tag in {"empty_open", "probe_reopen", "plastic_release"}:
            check_jaw_opening(target[5], measured[5])
        if self.open_trace is not None:
            previous = self.open_trace[-1]
            body_delta = max(abs(a-b) for a, b in zip(measured[:5], previous[:5]))
            if body_delta > 1:
                if (max(target[5], measured[5]) > APPROACH_JAW + 2
                        or max(abs(a-b) for a, b in zip(target[:5], measured[:5])) > 3):
                    self.open_trace = None
                else:
                    self.open_trace.append(measured)
        return measured

    def paper_clearance_pose(self, q):
        """Select a nearby higher endpoint before requesting descent review."""
        from test1_metric_plan import reject_contact_pose
        origin = self.arm.measure(q)["gripping_point_mm"]
        candidates = []
        centered = getattr(self,"sort3_model","73")=="57"
        for rise in range(4):
            for bend in (0,1,-1,2,-2,3,4,5,6):
                candidate = list(q)
                candidate[1] += rise
                candidate[2] += bend
                candidate[3] -= bend
                if not all(0<=v<=180 for v in candidate[1:4]):
                    continue
                lagged = candidate.copy()
                lagged[1] -= 2
                try:
                    reject_contact_pose(candidate)
                    reject_contact_pose(lagged)
                except ValueError:
                    continue
                xyz = self.arm.measure(candidate)["gripping_point_mm"]
                shift = math.dist(xyz[:2],origin[:2])
                dz = xyz[2]-origin[2]
                if shift>4 or not 0<=dz<=10 or lagged[1]<0:
                    continue
                if self.finger_gap([*lagged[:5],175])<6 or self.finger_gap([*candidate[:5],175])<10:
                    continue
                score = dz+shift+abs(bend)*.25
                if centered:
                    score = abs(self.finger_gap([*candidate[:5],GRIP[self.active_grasp]])-10) + shift + .1*abs(bend)
                candidates.append((score,candidate,lagged))
        for _,candidate,lagged in sorted(candidates):
            if (all(self.finger_gap([*candidate[:5],j])>=10 for j in range(q[5],176))
                    and all(self.finger_gap([*lagged[:5],j])>=6 for j in range(q[5],176))):
                return candidate
        raise Stop("No nearby paper pose retains closing clearance")

    def descend_joints(self, q_from, q_to, **kwargs):
        if self.active_grasp == "paper":
            # The base runner uses this same list for its post-descent servo
            # compensation. Keep it on the clearance-adjusted endpoint.
            q_to[:] = self.paper_clearance_pose(q_to)
        if self.active_grasp:
            _, frame = self.frame(f"{self.active_grasp}_before_descent")
            review = self.visual_gate("descent", frame, material=self.active_grasp,
                                      measured=self.rig.read(), proposed=q_to)
            if review["action"] != "proceed":
                raise Stop(f"{self.active_grasp}: the approach was not visually verified")
            closed = [*q_to[:5], GRIP[self.active_grasp]]
            gap = self.finger_gap(closed)
            if gap < 3:
                raise Stop(f"{self.active_grasp}: planned closing clearance is {gap:.1f} mm")
        if self.active_grasp != "paper":
            return super().descend_joints(q_from, q_to, **kwargs)
        start = np.array(self.arm.measure(q_from)["gripping_point_mm"])
        goal = np.array(self.arm.measure(q_to)["gripping_point_mm"])
        positions = np.linspace(start, goal, max(2, math.ceil(abs(goal[2]-start[2])/9.)+1))[1:-1]
        route = []
        previous = q_from
        for point in positions:
            pose = self.ik(point, previous, APPROACH_JAW)
            if max(abs(a-b) for a,b in zip(previous[:5], pose[:5])) > 14 or self.finger_gap(pose) < 15:
                raise Stop("Cartesian descent does not retain a continuous clear solution")
            route.append(pose)
            previous = pose
        if max(abs(a-b) for a,b in zip(previous[:5], q_to[:5])) > 14:
            raise Stop("Cartesian descent cannot reach the closing pose continuously")
        route.append(q_to)
        self.log("vertical_route", material="paper", waypoints=route, start_xyz=start.round(1), end_xyz=goal.round(1))
        measured = q_from
        for index,target in enumerate(route):
            kind, measured = super().descend_joints(measured, target, **kwargs)
            if kind == "contact":
                return kind, measured
            if len(route)>=4 and index+1==len(route)//2:
                _,frame=self.frame("paper_mid_descent")
                decision=self.visual_gate("descent",frame,material="paper",measured=self.rig.read(),
                                          proposed=q_to,midway=True)
                if decision["action"]!="proceed":
                    raise Stop("Mid-descent alignment not verified")
        return kind, measured

    def choose_pitch(self, xyz, seed, jaw):
        if self.active_grasp == "paper":
            view = paper_view(self, xyz, seed, jaw)
            if view is None:
                return None
            pitch, self.hov, pose = view
            self.log("paper_view", pitch=pitch, hover_mm=self.hov, target=pose)
            return pitch
        return super().choose_pitch(xyz, seed, jaw)

    def locate_fingers(self, q, tag):
        # At this left-edge hover the forearm hides the second tip.
        # Roll only for observation, then return before computing the descent.
        left_paper = (self.active_grasp == "paper" and self.active_pickup[0] < 160
                      and 130 <= q[0] <= 142 and 85 <= q[4] <= 95 and 35 <= q[5] <= 42)
        left_vinyl = (self.active_grasp == "vinyl" and tuple(self.active_pickup) == (116, 390)
                      and 140 <= q[0] <= 149 and 105 <= q[4] <= 118 and 35 <= q[5] <= 42)
        if left_paper or left_vinyl:
            roll_target = 125 if left_paper else 145
            view = [*q[:4], roll_target, q[5]]
            for roll in range(q[4], roll_target+1):
                for jaw in (q[5], 65, 95):
                    if self.finger_gap([*q[:4], roll, jaw]) < 35:
                        raise Stop("Insufficient clearance for left-edge observation")
            measured = self.goto(view, min_gap=35, chunk=4, tag="observe_left_tip")
            try:
                error = self.measure_finger_change(measured, tag)
            except Stop as exc:
                if str(exc) != "Finger position could not be verified at hover":
                    raise
                current=self.rig.read()
                if max(abs(a-b) for a,b in zip(current,measured))<=2 and current[5]<=42:
                    self.goto(q, min_gap=35, chunk=4, tag="restore_left_tip")
                raise
            restored = self.goto(q, min_gap=35, chunk=4, tag="restore_left_tip")
            if max(abs(a - b) for a, b in zip(restored, q)) > 3:
                raise Stop("Wrist did not return from observation")
            return error
        return self.measure_finger_change(q, tag)

    def measure_finger_change(self, q, tag):
        before, a = self.frame(tag + "_jawA")
        self.write([*q[:5], 95], 400)
        after, b = self.frame(tag + "_jawB")
        self.write(q, 400)
        predicted = finger_change_point(self.arm, q)
        pixel = project(predicted, self.cam)
        region = np.zeros(before.shape[:2], dtype=np.uint8)
        cv2.circle(region, tuple(np.rint(pixel).astype(int)), 65, 1, -1)
        changed = np.uint8((cv2.absdiff(before, after).max(axis=2) > 35) & (region > 0))
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        y, x = np.nonzero(changed)
        if len(x) < 150:
            raise Stop("Finger position could not be verified at hover")
        observed = np.array([x.mean(), y.mean()])
        if getattr(self,"sort3_model","73")=="57" and self.active_grasp in ("paper","vinyl"):
            # Equal weight for each side. A single visible jaw must not steer both.
            from test1_metric_plan import transform
            frames={"base_link":np.eye(4)}
            angles=np.deg2rad((np.asarray(q)-[90,90,90,90,90,30])*[1,-1,-1,-1,1,.6])
            ends=[]
            for i,(name,parent,origin,axis,mult,mesh) in enumerate(self.arm.joints):
                rot=cv2.Rodrigues(axis*angles[min(i,5)]*mult)[0]
                frames[name]=frames[parent] @ origin @ transform([0,0,0],rot)
                if name in ("Rlink2_Link","Llink2_Link"):
                    ends.append((frames[name] @ mesh)[:3].mean(axis=1))
            opened=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY)
            closed=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
            yy,xx=np.nonzero((opened<85)&(closed.astype(float)-opened>45))
            offsets=[]
            for end in ends:
                u,v=project(end,self.cam)
                use=(xx-u)**2+(yy-v)**2<=24**2
                if use.sum()>=60:
                    delta=np.array([np.median(xx[use])-u,np.median(yy[use])-v])
                    offsets.append(delta)
            if len(offsets)==2 and np.linalg.norm(offsets[0]-offsets[1])<=16:
                observed=pixel+np.mean(offsets,axis=0)
            else:
                self.log("jaw_pair_unresolved", visible=len(offsets))
                return None
        error = camera_point(observed, predicted[2], self.cam)[:2] - predicted[:2]
        self.log("fingers", frames=[a, b], measured=q, predicted_px=pixel.round(1), observed_px=observed.round(1),
                 correction_mm=error.round(1), changed_px=len(x))
        if np.linalg.norm(error) > 25:
            raise Stop("Finger correction exceeded the rule trial limit")
        return error

    def vinyl_side_view(self, xyz):
        return getattr(self,"sort3_model","73")=="57" and math.dist(xyz[:2],[192.,29.])<=25

    def target_xyz(self, name, pixel, offset):
        from test1_auto import GRASP_TRIM_MM, OBJECT_PIXEL_HEIGHT

        height = 32.0 if name == "plastic" else OBJECT_PIXEL_HEIGHT[name]
        xy = camera_point(pixel, NOMINAL_PLANE + height, self.cam)[:2]
        for _ in range(3):
            xy = camera_point(pixel, self.canvas(xy) + height, self.cam)[:2] - offset
        above = self.grasp_height(name)
        return np.array([*xy, self.canvas(xy) + above + GRASP_TRIM_MM]), REF_DEPTH[name], GRIP[name], above


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_runner(args, rig=None, write_ok=False):
    annotations = load(args.annotations)
    calibration = annotations.get("camera_override") or load(args.camera)
    runner = RuleRunner(rig, args.out, calibration, None, None, write_ok=write_ok)
    runner.sort3_model = annotations.get("sort3_model","73")
    runner.plane = load(args.canvas_map)["plane"]
    return runner


SORT_ORDER = ("paper", "vinyl", "plastic")


def fixed_order(materials):
    names = list(materials)
    ordered = [m for m in SORT_ORDER if m in names]
    if len(ordered) != len(names):
        raise Stop("Unexpected or repeated material in sorting plan")
    return ordered


def route(start, points, pads):
    order = fixed_order(points)
    if not order:
        return []
    current = start
    travel = 0.0
    for name in order:
        travel += math.dist(current, points[name]) + math.dist(points[name], pads[name])
        current = pads[name]
    return [{"distance_mm": round(travel, 1), "order": order}]


def paper_view(runner, xyz, seed, jaw):
    """Prefer a downward view with room for the jaw measurement and descent."""
    if getattr(runner,"sort3_model","73") in ("57","18"):
        return None
    for pitch, height in ((155,40.), (150,50.), (150,40.)):
        try:
            top = runner.ik_pitch([*xyz[:2], xyz[2]+height], seed, jaw, pitch)
            if min(top[1:4]) < 3 or min(runner.finger_gap([*top[:5],j]) for j in (jaw,65,95)) < 35:
                continue
            prev = top
            for dz in np.linspace(height, 0, 1+int(height/5))[1:]:
                nxt = runner.ik_pitch([*xyz[:2], xyz[2]+dz], prev, jaw, pitch)
                if max(abs(a-b) for a,b in zip(prev[:4],nxt[:4])) > 10 or runner.finger_gap(nxt)<15:
                    break
                prev = nxt
            else:
                return pitch, height, top
        except ValueError:
            continue
    return None


def check_hover(runner, name, xyz):
    seed = min(GRASP_HISTORY[name], key=lambda pose: math.dist(
        runner.arm.measure([*pose, 30])["gripping_point_mm"][:2], xyz[:2]))
    if name == "paper":
        view = paper_view(runner, xyz, seed, APPROACH_JAW)
        if view is not None:
            return view[2]
    if name == "vinyl" and runner.vinyl_side_view(xyz):
        seed = [*seed[:4],145]
    if name == "plastic":
        seed = [*seed[:4], BOTTLE_EXTERIOR_WRIST]
    for height in (HOVER, 40.0, 25.0):
        try:
            hover = runner.ik([*xyz[:2], xyz[2] + height], seed, APPROACH_JAW)
        except ValueError:
            continue
        if runner.finger_gap(hover) >= 35:
            return hover
    raise Stop(f"{name}: no hover with adequate modeled clearance")


def plan_relocation(runner, name, seed, bounds, avoid_pixels=(), can_land=None):
    rng = np.random.default_rng(seed)
    grip = GRIP[name]
    left, top, right, bottom = bounds
    for _ in range(64):
        radius, angle = rng.uniform(140, 195), rng.uniform(-30, 30)
        theta = np.radians(angle)
        xy = radius * np.array([np.cos(theta), np.sin(theta)])
        level = runner.canvas(xy)
        pixel = project([*xy, level], runner.cam)
        if not (left <= pixel[0] <= right and top <= pixel[1] <= bottom):
            continue
        if any(math.dist(pixel, previous) < 35 for previous in avoid_pixels):
            continue
        if can_land is not None and not can_land(pixel):
            continue
        initial = [90 + angle, 90, 20, 20, 90, grip]
        try:
            pose = runner.ik([*xy, level + 72], initial, grip)
            if runner.finger_gap(pose) < 18:
                continue
            runner.ik([*xy, level + 112], pose, grip)
        except ValueError:
            continue
        return {"xy": xy.round(1).tolist(), "pixel": pixel.round(1).tolist(), "angle": float(angle)}
    raise Stop("No reachable random location in the reviewed empty area")


def plan(args, can_land=None):
    runner = make_runner(args)
    annotations = load(args.annotations)
    objects = annotations["objects"]
    overrides = {}
    for name, xy in annotations.get("reviewed_pickup_xy", {}).items():
        point = np.asarray(xy, dtype=float)
        if name not in objects or point.shape != (2,) or not np.isfinite(point).all():
            raise Stop("The reviewed pickup must provide finite board-plane coordinates for a selected object")
        overrides[name] = point
    image = cv2.imread(str(args.before))
    if image is None:
        raise Stop("Plan image unreadable")
    radius = annotations.get("workspace_radius_mm")
    if radius is not None:
        origin = np.asarray(runner.cam.get("radial_origin_xy_mm"), dtype=float)
        if (not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0
                or origin.shape != (2,) or not np.isfinite(origin).all()):
            raise Stop("A workspace radius requires a positive radius and a calibrated origin")
    polygon = None
    if "workspace_polygon_px" in annotations:
        polygon = np.asarray(annotations["workspace_polygon_px"], dtype=np.float32)
        if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                or not np.isfinite(polygon).all() or cv2.contourArea(polygon) == 0):
            raise Stop("A workspace polygon requires at least three finite points enclosing an area")
    known_pads = annotations.get("known_pad_pixels")
    footprints = annotations.get("workspace_footprint_pixels", {})
    points, pads, pad_pixels, hover, skipped = {}, {}, {}, {}, {}
    height, width = image.shape[:2]
    relocating = "relocation_seed" in annotations
    for name, pickup in objects.items():
        color = COLORS[name]
        try:
            if not (15 <= pickup[0] < width - 15 and 15 <= pickup[1] < height - 15):
                raise Stop("pickup is outside the observable image area")
            if polygon is not None:
                # An elevated target such as a bottle rim can appear beyond the board edge.
                footprint = np.asarray(footprints.get(name, pickup), dtype=float)
                if (footprint.shape != (2,) or not np.isfinite(footprint).all()
                        or cv2.pointPolygonTest(polygon, tuple(footprint), False) < 0):
                    raise Stop("pickup footprint is outside the surveyed board polygon")
            point = runner.target_xyz(name, pickup, np.zeros(2))[0]
            if name in overrides:
                point[:2] = overrides[name]
            if radius is not None and math.dist(point[:2], origin) > radius:
                raise Stop("pickup is outside the annotated workspace")
            if (name == "plastic" and len(objects) > 1
                    and math.dist(pickup, [69, 368.5]) <= 2):
                raise Stop("left_rim_hidden_fingertip")
            hover_pose = check_hover(runner, name, point)
            if not relocating:
                choices = known_pads if known_pads is not None else destinations(image, need={color})
                if color not in choices:
                    raise Stop(f"{color} pad is unavailable")
                pixel = choices[color]
                if not (0 <= pixel[0] <= width - 1 and 0 <= pixel[1] <= height - 1):
                    raise Stop(f"{color} pad is outside the image area")
                pad_near(image, color, pixel)
                xy = camera_point(pixel, NOMINAL_PLANE, runner.cam)[:2]
                for _ in range(3):
                    xy = camera_point(pixel, runner.canvas(xy), runner.cam)[:2]
                pads[name] = xy
                pad_pixels[color] = pixel
        except (Stop, ValueError) as error:
            skipped[name] = str(error)
            continue
        points[name] = point
        hover[name] = hover_pose
    start_xyz = runner.arm.measure(annotations["start_joints"])["gripping_point_mm"]
    relocations = []
    if relocating:
        candidates = []
        for name, point in list(points.items()):
            try:
                landing = plan_relocation(runner, name, annotations["relocation_seed"],
                                          annotations["empty_relocation_bounds"],
                                          annotations.get("avoid_relocation_pixels", ()), can_land)
            except Stop as error:
                skipped[name] = str(error)
                del points[name], hover[name]
                continue
            travel = math.dist(start_xyz[:2], point[:2]) + math.dist(point[:2], landing["xy"])
            candidates.append((travel, name, landing))
        relocations = [
            {"route": {"distance_mm": round(travel, 1), "order": (name,)}, "landing": landing}
            for travel, name, landing in sorted(candidates)
        ]
        routes = [relocations[0]["route"]] if relocations else []
    else:
        routes = route(start_xyz[:2], {k: v[:2] for k, v in points.items()}, pads) if points else []
    result = {
        **annotations, "pads": {k: v for k, v in pad_pixels.items()},
        "points": {k: v.round(1).tolist() for k, v in points.items()},
        "pickup_pad_distance_mm": {k: round(math.dist(points[k][:2], v), 1) for k, v in pads.items()},
        "routes": routes,
        "hover": hover, "skipped": skipped,
    }
    if relocations:
        result["relocation"] = relocations[0]["landing"]
        result["relocation_options"] = relocations
    return result


def board_offsets(reference, current):
    """Match fixed pad corners during closure, independently of the grasp ROI."""
    a, b = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (reference, current))
    hsv = cv2.cvtColor(reference, cv2.COLOR_BGR2HSV)
    now = cv2.cvtColor(current, cv2.COLOR_BGR2HSV)
    offsets = {}
    for name, bands in (("red", [(0,10),(168,179)]), ("green", [(35,62)]), ("blue", [(95,135)])):
        mask = np.zeros_like(a)
        for lo, hi in bands:
            # Dark red bench trim touches the red pad at the right image border.
            mask |= cv2.inRange(hsv, (lo,85,115 if name=="red" else 40), (hi,255,255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if len(stats) < 2:
            continue
        # A green PCB on the moving arm can have more pixels than the pad.
        # Reject sparse components before choosing a reference landmark.
        solid = [row for row in stats[1:] if row[4] >= .55 * row[2] * row[3]]
        if not solid:
            continue
        x,y,w,h,area = max(solid, key=lambda row: row[4])
        if area < 700 or min(w,h) < 20:
            continue
        if name == "green":
            # A covered sheet has no reliable corners. Keep the two-landmark minimum.
            current_mask = cv2.inRange(now, (35,85,40), (62,255,255))
            visible = cv2.countNonZero(current_mask[max(0,y-14):y+h+14,max(0,x-14):x+w+14])
            if visible < .8 * area:
                continue
        region = np.zeros_like(mask)
        region[max(0,y-3):y+h+3,max(0,x-3):x+w+3] = 255
        corners = cv2.goodFeaturesToTrack(mask, 6, .1, 18, mask=region)
        shifts = []
        for point in (() if corners is None else corners):
            u,v = point[0].astype(int)
            if not (24 <= u < a.shape[1]-24 and 24 <= v < a.shape[0]-24):
                continue
            # A point midway along a straight green edge slides along it
            # when the arm covers the bottom corner. Only match end corners.
            if name == "green" and (min(abs(v-y), abs(v-y-h+1)) > 10 or
                                    min(abs(u-x), abs(u-x-w+1)) > 10):
                continue
            patch = a[v-10:v+11,u-10:u+11]
            if patch.std() < 10:
                continue
            search = b[v-24:v+25,u-24:u+25]
            _, score, _, (dx,dy) = cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
            if name == "green":
                # A passing link can cover a pad corner and resemble its edge in grayscale.
                patch_mask = mask[v-10:v+11,u-10:u+11] > 0
                found = now[v-24+dy:v-3+dy,u-24+dx:u-3+dx]
                green = cv2.inRange(found, (35,85,40), (62,255,255)) > 0
                if np.count_nonzero(patch_mask & green) < .8 * np.count_nonzero(patch_mask):
                    continue
            if score >= .9:
                shifts.append([dx-14,dy-14])
        if shifts:
            offsets[name] = np.median(shifts, axis=0).tolist()
    return offsets


def check_board_offsets(offsets):
    if len(offsets) < 2:
        raise Stop("Insufficient fixed pad landmarks during grasp")
    if any(math.hypot(*delta) >= 4 for delta in offsets.values()):
        raise Stop("Board registration changed during grasp")


def same_patch(reference, current, xy):
    x, y = (round(v) for v in xy)
    region = np.s_[y-15:y+16, x-15:x+16]
    a, b = reference[region], current[region]
    if a.shape != (31, 31, 3) or b.shape != a.shape:
        return False
    return float(np.median(cv2.absdiff(a, b))) <= 18


def pad_component(image, color, expected):
    # The red sheet is clipped at the image edge. Exposure can split its color mask.
    x, y = (round(v) for v in expected)
    left, top = max(0, x-62), max(0, y-62)
    crop = image[top:y+63, left:x+63]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bands = {"red": [(0, 10), (168, 179)], "green": [(35, 85)], "blue": [(95, 135)]}
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in bands[color]:
        mask |= cv2.inRange(hsv, (lo, 85, 100 if color=="red" else 40), (hi, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    label = labels[y-top, x-left]
    if not label or stats[label, cv2.CC_STAT_AREA] < 1200:
        raise Stop(f"{color}: the annotated pad is no longer visible")
    return labels == label, (left, top), centers[label] + [left, top]


def pad_near(image, color, expected):
    return pad_component(image, color, expected)[2]


def verify_pad(reference, current, color, expected):
    delta = pad_near(current, color, expected) - pad_near(reference, color, expected)
    if np.linalg.norm(delta) > 6:
        raise Stop(f"{color}: 기준 위치에서 {np.linalg.norm(delta):.1f}px 이동 (허용 6px)")
    return np.asarray(expected) + delta


def record_release(runner, name, pose):
    runner.stream.capture(runner.out / f"{name}_release_start.jpg")
    runner.log("release_start", material=name, video="frames.mjpeg", opening_target=pose)
    measured = runner.rig.read()
    if max(abs(a-b) for a,b in zip(measured[:5],pose[:5])) > 2 or measured[5] <= pose[5]:
        raise Stop("Release pose changed or jaw already open")
    gaps = [runner.finger_gap([*body, jaw]) for body in (measured[:5], pose[:5])
            for jaw in range(pose[5], measured[5]+1)]
    if not all(gap >= 12 for gap in gaps):
        raise Stop("Insufficient clearance during jaw opening")
    opened = runner.goto(pose, min_gap=12, chunk=8 if min(gaps) >= 35 else 6,
                         tag=f"{name}_release")
    check_jaw_opening(pose[5], opened[5])
    runner.log("release_end", material=name, video="frames.mjpeg")
    time.sleep(1.)
    runner.stream.capture(runner.out / f"{name}_release_end.jpg")
    runner.log("placement_window_end", material=name, recorded_frame=runner.stream.saved_index)
    return runner.stream.saved_index


def first_contact_receipt(reference, color, pad, window, decision, recording, output):
    frame = decision.get("first_contact_frame")
    if type(frame) is not int or not window[0] <= frame <= window[1]:
        raise Stop("First contact requires an overhead frame from the placement window")
    try:
        pixel = np.asarray(decision.get("contact_pixel"), dtype=float)
    except (TypeError, ValueError) as error:
        raise Stop("First contact requires coordinates on the board surface") from error
    if pixel.shape != (2,) or not np.isfinite(pixel).all():
        raise Stop("First contact requires coordinates on the board surface")
    mask, (left, top), _ = pad_component(reference, color, pad)
    x, y = round(pixel[0]) - left, round(pixel[1]) - top
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):
        raise Stop("First contact falls outside the visible destination sheet")
    with (recording / "frames.jsonl").open() as index:
        row = next((entry for entry in map(json.loads, index) if entry["frame"] == frame), None)
    if row is None:
        raise Stop("The recorded first-contact frame is missing")
    with (recording / "frames.mjpeg").open("rb") as video:
        video.seek(row["offset"])
        jpeg = video.read(row["bytes"])
    if len(jpeg) != row["bytes"] or cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) is None:
        raise Stop("The recorded first-contact frame is unreadable")
    output.write_bytes(jpeg)
    return {"overhead_frame": frame, "camera_t": row["t"], "contact_px": pixel.tolist(),
            "pad_color": color, "frame_file": output.name,
            "frame_sha256": hashlib.sha256(jpeg).hexdigest()}


def confirm_placement(runner, material, saved, reference, pad, window, **context):
    review = runner.visual_gate("placement", saved, material=material, video="frames.mjpeg",
                                pad_px=pad, contact_window=list(window), **context)
    if review["action"] != "proceed":
        return None, None
    if (review.get("final_coverage") is True and context.get("final_image",{}).get("verified")
            and context["final_image"].get("covered_fraction",0)>=.35):
        return {"basis":"after_return","camera_t":None,"frame_file":saved},None
    try:
        receipt = first_contact_receipt(reference, COLORS[material], pad, window, review,
                                        runner.out, runner.out / f"{material}_first_contact.jpg")
    except Stop as error:
        runner.log("placement_evidence_rejected", material=material, reason=str(error))
        return None, None
    pickup = review.get("resting_pickup_px")
    footprint = review.get("resting_footprint_px")
    if not valid_scene_pixel(pickup):
        return receipt, None
    if not valid_scene_pixel(footprint) or math.dist(pickup, footprint) > 80:
        footprint = None
    resting = {"after": saved, "next_pickup_px": pickup, "next_footprint_px": footprint,
               "frame_sha256": hashlib.sha256((runner.out / saved).read_bytes()).hexdigest()}
    return receipt, resting


def release_pose(runner, material, pad, grip, opening):
    for attempt in range(3):
        measured = runner.rig.read()
        _, frame = runner.frame(f"{material}_before_release_{attempt}")
        decision = runner.visual_gate("before_release", frame, material=material,
                                      pad_px=pad, measured=measured)
        if decision["action"] == "proceed":
            return [*measured[:5], opening]
        if decision["action"] != "adjust" or attempt == 2:
            raise Stop(f"{material}: placement approach was not visually verified")
        current = np.array(runner.arm.measure(measured)["gripping_point_mm"])
        # The reviewer supplies an estimated board-plane contact point, using both views.
        observed = np.asarray(decision.get("contact_pixel", pad), dtype=float)
        if observed.shape != (2,) or not np.isfinite(observed).all():
            raise Stop("Placement correction requires a visible estimated contact point")
        height = runner.canvas(current[:2])
        shift = camera_point(pad, height, runner.cam) - camera_point(observed, height, runner.cam)
        length = np.linalg.norm(shift[:2])
        lower_mm = decision.get("lower_mm", 0)
        if (not isinstance(lower_mm, (int, float)) or not np.isfinite(lower_mm)
                or not 0 <= lower_mm <= 12):
            raise Stop("Invalid placement height correction")
        if not np.isfinite(length) or (length < 2 and lower_mm < 2):
            raise Stop("Invalid placement correction")
        shift *= min(1., 20. / max(length, 1.))
        shift[2] = 0.
        above = np.array([0., 0., 30.])
        try:
            retract = runner.ik(current + above, measured, grip)
            cross = runner.ik(current + above + shift, retract, grip)
            corrected = runner.ik(current + shift - [0., 0., lower_mm], cross, grip)
        except ValueError as error:
            raise Stop(f"{material}: no reachable placement correction") from error
        runner.log("placement_correction", material=material, contact_px=observed,
                   shift_mm=shift.round(1), lower_mm=lower_mm, target=corrected)
        runner.goto(retract, min_gap=12, chunk=3, tag=f"{material}_placement_raise")
        runner.goto(cross, min_gap=25, chunk=3, tag=f"{material}_placement_shift")
        runner.goto(corrected, min_gap=12, chunk=3, tag=f"{material}_placement_lower")
    raise Stop("Placement review limit reached")


def resume_vinyl_release(runner, spec, reference):
    pad = spec["pads"]["red"]
    measured = runner.rig.read()
    if measured[5] < GRIP["vinyl"]:
        raise Stop("The measured jaw is no longer in the reviewed vinyl carry state")
    runner.log("resume_verified_carry", material="vinyl", measured=measured)
    start = runner.stream.index
    runner.log("placement_window_start", material="vinyl", recorded_frame=start)
    opening = release_pose(runner, "vinyl", pad, measured[5], placement_poses("vinyl", measured[5])[-1][5])
    end = record_release(runner, "vinyl", opening)
    runner.home("vinyl_return")
    _, saved = runner.frame("vinyl_after")
    receipt, resting = confirm_placement(runner, "vinyl", saved, reference, pad, (start, end))
    runner.log("verify", material="vinyl", after=saved, release_video="frames.mjpeg",
               placement_confirmed=receipt is not None, first_contact=receipt, resting_pickup=resting)
    if receipt is None:
        raise Stop("Vinyl first contact was not verified inside red")
    runner.log("result", placed=["vinyl"], count=1)


def check_vinyl_carry(runner, before, pickup, destination):
    if math.dist(pickup, destination) < 40:
        return
    reference = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    samples, frames = [], []
    for _ in range(3):
        current, _, frame_index = runner.stream.fresh()
        frames.append(frame_index)
        samples.append(vinyl_source_scores(reference, cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), pickup))
    remains = vinyl_still_at_source(samples)
    runner.log("vinyl_carry_source_check", material="vinyl", source_px=pickup,
               checked_frames=frames, scores=samples, source_match=remains)
    if remains:
        _, frame = runner.frame("vinyl_carry_source_visible")
        runner.log("carry_guard", material="vinyl", frame=frame, retained_after_motion=False,
                   grasp_evidence_uncertain=True, reason="Vinyl still visible at pickup")
        runner.home("vinyl_carry_guard_return")
        raise Stop("The vinyl still appears at its pickup point after the carry motion")


def confirm_carry(runner, material, tag, lift):
    _, frame = runner.frame(tag)
    decision = runner.visual_gate("carry", frame, material=material, lift=lift)
    retained = decision.get("retained_after_motion")
    if decision["action"] == "proceed" and retained is not False:
        retained = True
    runner.log("carry_verdict", material=material, lift=lift, frame=decision["reviewed_frame"],
               retained_after_motion=retained if type(retained) is bool else None,
               reason=decision.get("reason"))
    if decision["action"] != "proceed" or retained is not True:
        raise Stop(f"{material}: the paired images did not confirm retention after the raise")


# Camera-specific field experiments. Never extrapolate a path to a new bottle position.
REVIEWED_NECK_ROUTES = {
    # 68 mm rim experiment. Command 92 for measured yaw 91, verify before closure.
    (228, 228): [
        [92, 67, 63, 9, 103, 30],
        [92, 66, 62, 9, 103, 30],
        [92, 64, 61, 9, 103, 30],
        [92, 63, 61, 10, 103, 30],
        [92, 61, 60, 10, 103, 30],
        [92, 59, 59, 10, 103, 30],
        [92, 57, 59, 11, 103, 30],
        [92, 55, 58, 12, 103, 30],
    ],
    (335, 276): [
        [63, 78, 58, 4, 102, 30],
        [63, 77, 57, 4, 102, 30],
        [63, 75, 56, 4, 102, 30],
        [63, 74, 55, 4, 102, 30],
        [63, 72, 54, 4, 102, 30],
        [63, 70, 54, 5, 102, 30],
        [63, 68, 53, 5, 102, 30],
        [63, 66, 52, 6, 102, 30],
    ],
    # Right-hand scene, lower contact with joint 4 away from its end stop.
    (364, 282): [
        [57, 78, 58, 4, 102, 30],
        [57, 77, 57, 4, 102, 30],
        [57, 75, 56, 4, 102, 30],
        [57, 74, 55, 4, 102, 30],
        [57, 72, 54, 4, 102, 30],
        [57, 70, 54, 5, 102, 30],
        [57, 68, 53, 5, 102, 30],
        [57, 66, 52, 6, 102, 30]
    ],
    (368, 285): [
        [58, 86, 53, 0, 75, 30],
        [58, 84, 52, 0, 75, 30],
        [58, 83, 51, 0, 75, 30],
        [58, 81, 50, 0, 75, 30],
        [58, 79, 50, 0, 75, 30],
        [58, 76, 50, 0, 75, 30],
        [58, 74, 50, 0, 75, 30],
        [58, 71, 50, 0, 75, 30]
    ],
    (367, 290): [
        [57, 87, 50, 1, 94, 30],
        [57, 85, 49, 1, 94, 30],
        [57, 84, 48, 1, 94, 30],
        [57, 82, 47, 1, 94, 30],
        [57, 80, 46, 2, 94, 30],
        [57, 78, 45, 2, 94, 30],
        [57, 76, 44, 3, 94, 30],
        [57, 74, 43, 4, 94, 30]
    ],
    (364.5, 299.0): [
        [56, 108, 16, 21, 89, 30],
        [56, 107, 15, 21, 89, 30],
        [56, 106, 14, 21, 89, 30],
        [56, 104, 13, 22, 89, 30],
        [56, 102, 12, 22, 89, 30],
        [56, 100, 11, 23, 89, 30],
        [56, 97, 10, 24, 89, 30],
        [56, 95, 9, 25, 89, 30]
    ],
    (367, 298): [
        [56, 108, 16, 21, 89, 30],
        [56, 107, 15, 21, 89, 30],
        [56, 106, 14, 21, 89, 30],
        [56, 104, 13, 22, 89, 30],
        [56, 102, 12, 22, 89, 30],
        [56, 100, 11, 23, 89, 30],
        [56, 97, 10, 24, 89, 30],
        [56, 94, 9, 25, 89, 30]
    ],
    (369.0, 294.0): [
        [57, 106, 16, 23, 88, 30],
        [57, 105, 15, 23, 88, 30],
        [57, 103, 14, 23, 88, 30],
        [57, 101, 13, 24, 88, 30],
        [57, 99, 12, 24, 88, 30],
        [57, 97, 11, 25, 88, 30],
        [57, 95, 10, 26, 88, 30],
        [57, 93, 9, 27, 88, 30]
    ],
}


def reviewed_neck_route(pickup, fit):
    return (fit.get("pickup") == pickup and len(fit["model"]["view"]) == 2
            and min(fit["model"]["view"]) >= .25
            and fit["route"] and fit["route"] == REVIEWED_NECK_ROUTES.get(tuple(pickup)))


def stationary_right_bottle(grip, lift, windows=((405,290,12,12), (420,312,12,12))):
    """Veto a transfer if both calibrated bottle edges remain at the pickup."""
    if any(im is None or im.shape != (480, 640) for im in (grip, lift)):
        raise Stop("Missing calibrated overhead pair")
    for x, y, _, _ in windows:
        patch = grip[y-12:y+13, x-12:x+13]
        search = lift[y-24:y+25, x-24:x+25]
        _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
        if patch.std() < 2 or score < .90 or math.dist(point, (12, 12)) > 2:
            return False
    return True


def check_jaw_opening(target, measured):
    if measured - target > 3:
        raise Stop(f"Jaw opening not followed: commanded {target}, measured {measured}")


def neck_contact_balance(arm, joints, axis, jaw):
    """Distances to the upright neck axis at predicted closure, in mm."""
    mesh = auto.finger_points(arm, [*joints[:5], jaw]) - np.asarray(axis)
    offset, distances = 0, []
    for name, *_, points in arm.joints:
        if name not in auto.FINGER_LINKS:
            continue
        end = offset + points.shape[1]
        if name in ("Rlink2_Link", "Llink2_Link"):
            tip = mesh[offset:end]
            band = tip[(tip[:, 2] < -1) & (tip[:, 2] > -14)]
            if not len(band):
                return None
            distances.append(float(np.linalg.norm(band[:, :2], axis=1).min()))
        offset = end
    return distances if len(distances) == 2 else None


def centered_neck(distances):
    return (distances is not None and len(distances) == 2
            and all(12 <= r <= 14.5 for r in distances)
            and abs(distances[0] - distances[1]) <= 1.5)


def surveyed_neck_trial(runner, pickup, fit=None):
    """Observe the left edge or run a supervised right-hand neck trial."""
    rig, over, out = runner.rig, runner.stream, runner.out
    route = [[133,102,17,31,93,30],[133,100,16,31,93,30],[133,98,15,31,93,30],
             [133,96,14,31,93,30],[133,94,13,31,93,30],[133,92,12,30,93,30],
             [133,90,11,30,93,30]]
    if fit is not None:
        route = fit["route"]
        if not reviewed_neck_route(pickup, fit) or any(runner.finger_gap(q)<72 for q in route):
            raise Stop("Unverified neck route")
    elif math.dist(pickup, [74,376]) > 2:
        raise Stop("Rim outside surveyed neck trial")
    runner.goto([route[0][0],*HOME[1:]],min_gap=72,chunk=3,tag='neck_view_yaw')
    runner.goto([route[0][0],*route[0][1:]],min_gap=72,chunk=3,tag='neck_view_hover')
    _,frame=runner.frame('plastic_neck_hover')
    verdict=runner.visual_gate('descent',frame,material='plastic',
                               proposed=route[-1],measured=rig.read())
    if verdict['action']!='proceed':
        raise Stop('Open approach was not cleared')
    baseline_gray=cv2.cvtColor(cv2.imread(str(out/verdict['reviewed_frame'])),cv2.COLOR_BGR2GRAY)
    baseline_gray=cv2.GaussianBlur(baseline_gray,(5,5),0)
    # Use the far body edge, which remains visible after the jaws obscure the rim.
    body_windows = ((405,290,12,12),(420,312,12,12)) if fit else ((151,364,15,20),(154,382,11,15))
    if fit and tuple(pickup) == (228, 228):
        body_windows = ((251,214,12,12), (285,234,12,12))
    elif fit and tuple(pickup) == (364, 282):
        body_windows = ((410,278,12,12), (423,300,12,12))
    elif fit and tuple(pickup) == (368, 285):
        body_windows = ((414,285,12,12), (420,304,12,12))
    elif fit and tuple(pickup) == (335, 276):
        body_windows = ((375,269,12,12), (392,280,12,12))
    def bottle_body_shift(photo):
        gray=cv2.GaussianBlur(cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY),(5,5),0)
        offsets=[]
        for x,y,w,h in body_windows:
            patch=baseline_gray[y-h:y+h+1,x-w:x+w+1]
            search=gray[y-h-14:y+h+15,x-w-14:x+w+15]
            _, score, _, (u,v)=cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
            if score>=.88 and 0<u<28 and 0<v<28:
                offsets.append(np.array([u-14,v-14]))
        if len(offsets)==2 and np.linalg.norm(offsets[0]-offsets[1])<=2:
            return ((offsets[0]+offsets[1])/2).tolist()
        return None

    for pose in route[1:]:
        runner.goto([pose[0],*pose[1:]],min_gap=45,chunk=2,tag='neck_view_lower')
        time.sleep(.25)
        current,fresh=runner.frame('bottle_descent_guard')
        samples=[bottle_body_shift(current)]+[bottle_body_shift(over.fresh()[0]) for _ in range(4)]
        valid=[x for x in samples if x is not None]
        shift=max(valid,key=np.linalg.norm) if len(valid)>=3 else None
        runner.log('bottle_descent_guard',frame=fresh,shift_px=shift,measured=rig.read())
        if shift is None or np.linalg.norm(shift)>=3:
            runner.visual_gate('preclose',fresh,material='plastic',measured=rig.read(),
                               approach_body_shift_px=shift,retreat_requested=True)
            raise Stop('Bottle position uncertain during open approach')
    image,frame=runner.frame('plastic_neck_open')
    open_pose = rig.read()
    balance = neck_contact_balance(runner.arm, open_pose, fit['axis'], fit['model']['jaw']) if fit else None
    centered = centered_neck(balance) and open_pose[5] <= 32
    verdict=runner.visual_gate('preclose',frame,material='plastic',measured=open_pose,
                               predicted_radii_mm=balance, centered=centered,
                               stage='tracked_probe' if fit else 'observation_only',
                               retreat_requested=not centered, target_center_pose=route[-1],
                               shift_px=bottle_body_shift(image), requires_exterior_sides=True)
    if not fit:
        raise Stop("Left-edge neck observation complete. Exterior contact unverified.")
    if not centered:
        raise Stop('Neck outside predicted bilateral contact band')
    if verdict['action']!='proceed' or not verdict.get('tracked_probe') or verdict.get('exterior_sides_confirmed') is not True:
        raise Stop('No supervised probe requested')
    current=rig.read()
    if max(abs(x-y) for x,y in zip(current[:5],route[-1][:5]))>2:
        raise Stop('Pose off target')
    if current[:5] != open_pose[:5] or current[5] > 32:
        raise Stop('Open pose changed after alignment review')
    body=current[:5]
    trace = runner.open_trace
    if min(runner.finger_gap([*body,j]) for j in range(30,151))<25:
        raise Stop('Insufficient jaw clearance')
    def reopen(reason):
        runner.goto([*body,30],min_gap=25,chunk=4,tag='probe_reopen')
        runner.open_trace = trace
        runner.closure_reference = None
        _,photo=runner.frame('reopened')
        runner.visual_gate('preclose',photo,material='plastic',measured=rig.read(),
                           retreat_requested=True,reason=reason)
        raise Stop(reason)
    probe_reference,_,_=over.fresh()
    runner.closure_reference = probe_reference.copy()
    runner.check_registration()
    baseline_gray=cv2.GaussianBlur(cv2.cvtColor(probe_reference,cv2.COLOR_BGR2GRAY),(5,5),0)
    for jaw in [34,38,42,46,54,62,70,78,86,90,94,98,100,106,112,116,120,123,126,129,132,135,138,140,143,146,149]:
        measured=runner.write([*body,jaw],400)
        # A dropped initial command can look like grip resistance at full opening.
        # Repeat only the identical first setpoint with unchanged open feedback.
        if jaw == 34 and measured == current and current[5] == 30:
            sample, _, _ = over.fresh()
            delta = bottle_body_shift(sample)
            if delta is not None and np.linalg.norm(delta) < 1:
                runner.log("probe_open_retry", measured=measured, shift_px=delta)
                measured=runner.write([*body,jaw],400)
        if max(abs(a-b) for a,b in zip(measured[:5],body))>2:
            raise Stop('Probe arm drift')
        shifts=[]
        last_time=time.monotonic()
        for _ in range(7):
            photo,_,idx=over.fresh()
            if time.monotonic()-last_time>.8:
                raise Stop("Stale bottle view")
            last_time=time.monotonic()
            shifts.append(bottle_body_shift(photo))
        runner.log('tracked_probe',commanded=jaw,measured=measured,shifts=shifts)
        reliable=[x for x in shifts if x is not None]
        uncertain=len(reliable)<4 or any(np.linalg.norm(x)>=3 for x in reliable)
        measured=rig.read()
        resistance=jaw-measured[5]>=3
        if uncertain or resistance or jaw in (86,98,112,120,132,140,146,149):
            _,photo=runner.frame('probe_review')
            decision=runner.visual_gate('wide_close',photo,material='plastic',measured=measured,
                          commanded=jaw,shifts=shifts,resistance=resistance,uncertain=uncertain)
            if decision['action']!='proceed':
                raise Stop('Probe stopped')
            if decision.get('reopen'):
                reopen('Probe returned after visual inspection')
            if uncertain or resistance or jaw==149:
                if decision.get('test_lift') and resistance and jaw>=120 and not uncertain:
                    break
                reopen('Probe ended before lift')
    grip=jaw
    if not resistance: reopen('No grip resistance')
    _,frame=runner.frame('plastic_grip')
    runner.final_grip_resistance=resistance
    runner.log('grip',material='plastic',frame=frame,measured=measured,commanded=grip,
               resisted=resistance)
    runner.neck_hold = grip
    for pose in reversed(route[:-1]):
        runner.goto([pose[0],*pose[1:5],grip],min_gap=25,chunk=2,tag='plastic_lift')
    _,lift=runner.frame('plastic_lift')
    if stationary_right_bottle(cv2.imread(str(out/frame), 0), cv2.imread(str(out/lift), 0),
                               windows=body_windows):
        runner.log("carry_guard", material="plastic", frame=lift, reason="Both body edges stationary")
        raise Stop("Bottle still visible at pickup after lift")
    runner.closure_reference = None
    return rig.read(), grip, lift, resistance


def empty_demo(runner, name, spec, reference, reason):
    """Show the destination with empty jaws, never issue a placement receipt."""
    q=runner.rig.read()
    if STOP.exists() or runner.sort3_model!="57" or time.monotonic()>=runner.deadline:
        raise Stop("Demo unavailable")
    missed=reason=="verified_miss" and runner.jaw_authorized and 173<=q[5]<=177
    if not missed and (not 27<=q[5]<=42 or runner.jaw_authorized):
        raise Stop("Demo requires an empty open jaw")
    before,frame=runner.frame("demo_check")
    verify_pad(reference,before,COLORS[name],spec["pads"][COLORS[name]])
    answer=runner.visual_gate("demo",frame,material=name,measured=q,missed=missed)
    if answer["action"]!="proceed":
        raise Stop("Demo view changed")
    runner.log("demo_start",material=name,reason=reason)
    runner.pitch=None
    runner.visual_shift=None
    runner.open_trace=None
    def guard():
        if STOP.exists() or time.monotonic()>=runner.deadline:
            raise Stop("Demo interrupted")
        check_board_offsets(board_offsets(before,runner.stream.fresh()[0]))
    def move(target):
        guard()
        start=runner.rig.read()
        span=max(abs(a-b) for a,b in zip(start,target))
        for v in np.linspace(start,target,span+2):
            if runner.finger_gap(v)<60 or runner.arm.measure(v)["lowest_finger_mm"]<135:
                raise Stop("Demo path below elevated corridor")
        if max(abs(a-b) for a,b in zip(start[:5],target[:5]))<=2 and abs(start[5]-target[5])>10:
            actual=runner.write([*start[:5],target[5]],650)
        else:
            actual=runner.goto(target,min_gap=60,chunk=6,tag="demo_move")
        if max(abs(a-b) for a,b in zip(actual,target))>3:
            raise Stop("Demo feedback differs")
    if missed:
        guard()
        if min(runner.finger_gap([*q[:5],j]) for j in range(30,q[5]+1))<60:
            raise Stop("Demo jaw stroke is too low")
        q=runner.write([*q[:5],30],950)
        if not 27<=q[5]<=33:
            raise Stop("Demo opening not verified")
        runner.jaw_authorized=False
    lift,path=open_return_plan(runner,q)
    for target in lift+path:
        guard()
        measured=runner.write(target,330)
        if max(abs(a-b) for a,b in zip(measured,target))>3 or runner.finger_gap(measured)<18:
            raise Stop("Demo retreat feedback differs")
    yaw=placement_poses(name,95,blue_right=spec.get("blue_right") is True)[0][0]
    folded=[yaw,*HOME[1:5],95]
    move([*HOME[:5],95])
    move(folded)
    destination=placement_poses(name,95,blue_right=spec.get("blue_right") is True)[0]
    # Stop the gesture above other objects, with room for the opening stroke.
    for alpha in (.82,.76,.70,.64,.58,.52,.46):
        point=np.rint(np.add(folded,alpha*np.subtract(destination,folded))).astype(int).tolist()
        if all(runner.finger_gap(q)>=65 and runner.arm.measure(q)["lowest_finger_mm"]>=150
               for jaw in (30,95) for q in np.linspace([*folded[:5],jaw],[*point[:5],jaw],36)):
            break
    else:
        raise Stop("No elevated demo route")
    move(point)
    move([*point[:5],30])
    move([*folded[:5],30])
    move(HOME)
    runner.log("demo_complete",material=name,placed=False,color=COLORS[name])


def execute(args, runner, reference, selected, spec):
    if spec.get("resume_vinyl_release") is True:
        return resume_vinyl_release(runner, spec, reference)
    finished = []
    demos = []
    contacts = {}
    for name in selected:
        if time.monotonic() >= args.deadline:
            raise Stop("Time limit reached between transfers")
        pixel = spec["objects"][name]
        pad_key = COLORS[name]
        if len(selected) > 1:
            runner.stream.track_regions(pixel, spec["pads"][pad_key])
            if finished or demos:
                current = runner.rig.read()
                if max(abs(a-b) for a, b in zip(current, HOME)) > 3 or STOP.exists():
                    raise Stop("The previous transfer did not finish at the expected home pose")
                runner.open_trace = [current]
                runner.jaw_authorized = False
                runner.visual_shift = None
        before, frame = runner.frame(f"{name}_before")
        pad = (spec["relocation"]["pixel"] if "relocation" in spec
               else verify_pad(reference, before, pad_key, spec["pads"][pad_key]))
        if not same_patch(reference, before, pixel):
            raise Stop(f"{name}: the pickup scene or destination moved")
        if name == "plastic" and spec.get("review_wrist_center") is True:
            runner.wrist_observation(pixel, spec["reviewed_pickup_xy"][name], reference,
                                     observation_only=spec.get("wrist_only") is True,
                                     trace_left=spec.get("trace_left_view") is True)
            if spec.get("wrist_only") is True:
                runner.log("result", count=0, placed=[], wrist_only=True)
                return
            before, frame = runner.frame("plastic_recheck")
            if not same_patch(reference, before, pixel):
                raise Stop("Bottle changed after wrist alignment")
            pad = verify_pad(reference, before, pad_key, spec["pads"][pad_key])
        runner.log("acquire", material=name, pixel=pixel, pad=pad, frame=frame)
        if name == "plastic" and spec.get("pet_fit"):
            if selected != ["plastic"] or "host_capture" not in spec:
                raise Stop("Requires a dedicated fresh trial")
            elevated, grip, lift, held = surveyed_neck_trial(runner, pixel, spec["pet_fit"])
        elif name == "plastic" and spec.get("neck_fit_trial") is True:
            if selected != ["plastic"] or not spec.get("review_wrist_center") or "host_capture" not in spec:
                raise Stop("Measured neck approach requires an isolated wrist-checked trial")
            surveyed_neck_trial(runner, pixel)
            raise Stop("Observation cannot start a transfer")
        else:
            try:
                elevated, grip, lift, held = runner.grasp(name, pixel, spec.get("reviewed_pickup_xy", {}).get(name))
            except Stop as exc:
                eligible={"No nearby paper pose retains closing clearance",
                          f"{name}: the approach was not visually verified",
                          "Mid-descent alignment not verified",
                          f"{name}: fingers and object were not aligned"}
                if (runner.sort3_model!="57" or str(exc) not in eligible or "host_capture" not in spec
                        or "relocation" in spec or runner.jaw_authorized or STOP.exists()):
                    raise
                empty_demo(runner,name,spec,reference,str(exc))
                demos.append(name)
                continue
        context = {}
        if name == "paper":
            evidence = paper_lift_evidence(before, cv2.imread(str(runner.out / lift)),
                                           pixel, held, grip, elevated[5])
            context["paper_lift_evidence"] = evidence
            runner.log("paper_lift_evidence", material=name, frame=lift, **evidence)
            if evidence["stop_before_carry"] and runner.sort3_model!="57":
                runner.log("carry_guard", material=name, frame=lift,
                           reason="Paper visible at pickup with an empty elevated jaw")
                runner.home("paper_empty_grip")
                raise Stop("Paper remains at pickup and the elevated jaw shows no grip resistance")
        review = runner.visual_gate("lift", lift, material=name, jaw_resistance=bool(held), **context)
        lift = review["reviewed_frame"]
        runner.log("grasp_verdict", material=name, frame=lift,
                   confirmed=True if review["action"] == "proceed" else (
                       False if review.get("lift_outcome") == "missed" else None),
                   jaw_resistance=bool(held), reason=review.get("reason"))
        if review["action"] != "proceed":
            if (review.get("lift_outcome")=="missed" and not held and grip==175
                    and "host_capture" in spec and "relocation" not in spec and runner.sort3_model=="57"):
                empty_demo(runner,name,spec,reference,"verified_miss")
                demos.append(name)
                continue
            raise Stop(f"{name}: stopped at lift review")
        runner.pitch = None
        if "relocation" in spec:
            destination = spec["relocation"]
            xy = destination["xy"]
            level = runner.canvas(xy)
            current = runner.rig.read()
            wrist = current[4]
            hover = runner.ik([*xy, level + 112],
                              [90 + destination["angle"], 90, 20, 20, wrist, grip], grip)
            place = runner.ik([*xy, level + 72], hover, grip)
            carry = [*HOME[1:4], wrist, grip]
            runner.goto([current[0], *carry], min_gap=27, chunk=3, tag="relocate_raise")
            confirm_carry(runner, name, f"{name}_relocate_raised", lift)
            runner.goto([hover[0], *carry], min_gap=27, chunk=3, tag="relocate_turn")
            runner.goto(hover, min_gap=27, tag="relocate_hover")
            runner.goto(place, min_gap=18, tag="relocate_lower")
            point = destination["pixel"]
            if name == "vinyl":
                check_vinyl_carry(runner, before, pixel, point)
            opening = release_pose(runner, name, point, grip, placement_poses(name, grip)[-1][5])
            record_release(runner, name, opening)
            runner.home("relocate_return")
            _, saved = runner.frame(f"{name}_relocated")
            review = runner.visual_gate("relocation", saved, material=name, video="frames.mjpeg", destination_px=point)
            confirmed = review["action"] == "proceed"
            pickup = review.get("next_pickup_px")
            footprint = review.get("next_footprint_px")
            if not valid_scene_pixel(pickup) or math.dist(pickup, point) > 40:
                pickup = None
            if not valid_scene_pixel(footprint) or pickup is None or math.dist(pickup, footprint) > 80:
                footprint = None
            runner.log("relocation_result", material=name, after=saved, expected_px=point, confirmed=confirmed,
                       next_pickup_px=pickup if confirmed else None, next_footprint_px=footprint if confirmed else None,
                       frame_sha256=hashlib.sha256((runner.out / saved).read_bytes()).hexdigest())
            if not confirmed:
                raise Stop("The random relocation could not be verified")
            runner.log("result", placed=[], count=0, relocated=[name])
            return
        poses = placement_poses(name, grip, blue_right=spec.get("blue_right") is True)
        if "drop_pixel" in spec:
            point = camera_point(spec["drop_pixel"], runner.canvas([0, 0]), runner.cam)
            point[2] = spec["drop_tcp_height_mm"]
            place = runner.ik(point, poses[0], grip)
            if runner.finger_gap(place) < 12:
                raise Stop("Calculated paper placement clearance is too small")
            runner.log("drop_target", material=name, pixel=spec["drop_pixel"], target=place)
            poses = [place, [*place[:5], poses[-1][5]]]
        else:
            runner.log("fixed_placement", material=name, color=pad_key,
                       holding_targets=poses[:-1], opening_deg=poses[-1][5])
        move = runner.goto if "drop_pixel" in spec else runner.fixed_move
        current = runner.rig.read()
        carry = [*HOME[1:5], grip]
        move([current[0], *carry], min_gap=27, tag=f"{name}_raise_for_transfer")
        confirm_carry(runner, name, f"{name}_transfer_raised", lift)
        move([poses[0][0], *carry], min_gap=27, tag=f"{name}_turn_above_board")
        start = runner.stream.index
        runner.log("placement_window_start", material=name, recorded_frame=start)
        for pose in poses[:-1]:
            move(pose, min_gap=12, tag=f"{name}_place")
        if name == "vinyl":
            check_vinyl_carry(runner, before, pixel, pad)
        opening_pose = release_pose(runner, name, pad, grip, poses[-1][5])
        end = record_release(runner, name, opening_pose)
        runner.home(f"{name}_return")
        after, saved = runner.frame(f"{name}_after")
        try:
            evidence = verify_transfer(before, after, pad, pixel)
        except RuntimeError as error:
            evidence = {"final_image_error": str(error)}
        receipt, resting = confirm_placement(runner, name, saved, before, pad, (start, end), final_image=evidence)
        runner.log("verify", material=name, lift=lift, after=saved, release_video="frames.mjpeg",
                   placement_confirmed=receipt is not None,
                   first_contact=receipt if receipt and receipt.get("camera_t") is not None else None,
                   resting_pickup=resting,
                   final_image=evidence)
        if receipt is None:
            raise Stop(f"{name}: contact within the destination pad was not verified")
        finished.append(name)
        contacts[name] = receipt["camera_t"]
        runner.log("transfer_complete", material=name, contact_seconds=contacts[name],
                   placed=list(finished), remaining_seconds=(round(180 - contacts[name], 3)
                   if contacts[name] is not None else None))
    timing = {}
    if set(contacts) == set(COLORS) and None not in contacts.values():
        timing = dict(first_contact_seconds=contacts, within_180_seconds=max(contacts.values()) <= 180)
    runner.log("result", placed=finished, count=len(finished), demonstrated=demos, **timing)


def home_steps(q, gap, *, chunk=5):
    """Only recover an already open arm above the work surface, folding before yaw."""
    if (len(q)!=6 or any(type(v) is not int for v in q)
            or any(not 0 <= v <= 180 for v in q[:4]) or not 0 <= q[4] <= 270
            or not 27 <= q[5] <= 42):
        raise Stop("Open gripper and valid joint readings required for return")
    targets, _ = checked_home_path(q, gap, minimum=60)
    steps = []
    for target in targets:
        span = max(abs(a-b) for a,b in zip(q,target))
        for point in np.linspace(q,target,math.ceil(span/chunk)+1)[1:]:
            pose = np.rint(point).astype(int).tolist()
            previous = steps[-1] if steps else q
            if not all(gap(v)>=60 for v in np.linspace(previous,pose,chunk+1)):
                raise Stop("Insufficient clearance for empty return")
            steps.append(pose)
        q = target
    return steps


def open_return_plan(runner, initial):
    """Lift vertically at fixed yaw, roll and opening before folding or turning."""
    gap = runner.finger_gap
    if (len(initial)!=6 or any(type(v) is not int for v in initial)
            or any(not 0<=v<=180 for v in initial[:4]) or not 0<=initial[4]<=270
            or not 27<=initial[5]<=42 or not gap(initial)>=18):
        raise Stop("Open jaws and clearance for vertical return required")
    pose = initial
    lift = []
    origin = np.asarray(runner.arm.measure(initial)["gripping_point_mm"])
    if gap(initial)<60:
        for height in range(8,65,8):
            try:
                target = runner.ik(origin+[0,0,height], pose, initial[5])
            except ValueError as exc:
                raise Stop("Vertical return unreachable") from exc
            target[0],target[4],target[5] = initial[0],initial[4],initial[5]
            span = max(abs(a-b) for a,b in zip(target,pose))
            if span>5 or not gap(target)>gap(pose):
                raise Stop("Vertical return does not gain clearance continuously")
            for q in np.linspace(pose,target,span+1):
                xy = runner.arm.measure(q)["gripping_point_mm"][:2]
                if not gap(q)>=gap(pose) or math.dist(xy,origin[:2])>4:
                    raise Stop("Vertical return leaves the pickup column")
            lift.append(target)
            pose = target
            if gap(pose)>=68:
                break
    return lift, home_steps(pose,gap,chunk=8)


def supervised_home(runner, reference, initial, before, frame):
    marker = STOP.stat().st_mtime_ns
    offsets = board_offsets(reference,before)
    runner.log("home_registration",offsets=offsets)
    check_board_offsets(offsets)
    wide = 14<=initial[5]<27 and initial[1]>=150
    reopen = wide or 173<=initial[5]<=177
    def planned(q):
        if reopen:
            if wide and (q[1]<150 or not 14<=q[5]<27 or runner.finger_gap([*q[:5],30])<60 or runner.arm.measure([*q[:5],30])["lowest_finger_mm"]<150):
                raise Stop("Wide jaw normalization requires elevated pose")
            if not wide and min(runner.finger_gap([*q[:5],j]) for j in range(30,q[5]+1))<18:
                raise Stop("Insufficient clearance to reopen")
            q=[*q[:5],30]
        return open_return_plan(runner,q)
    lift,path = planned(initial)
    runner.log("empty_home_plan",steps=len(lift)+len(path),vertical_steps=lift,measured=initial)
    answer = runner.visual_gate("home",frame,stopped=True,measured=initial)
    if answer.get("action")!="proceed" or answer.get("empty_and_clear") is not True:
        raise Stop("Empty return not confirmed")
    current = runner.rig.read()
    if max(abs(a-b) for a,b in zip(initial,current))>2:
        raise Stop("Return start changed")
    lift,path = planned(current)
    check_board_offsets(board_offsets(reference,runner.stream.fresh()[0]))
    if not STOP.is_file() or STOP.stat().st_mtime_ns!=marker:
        raise Stop("Stop marker changed")
    STOP.unlink()
    try:
        if reopen:
            target=[*current[:5],30]
            current=runner.write(target,950)
            if not 27<=current[5]<=33 or max(abs(a-b) for a,b in zip(current,target))>3:
                raise Stop("Reopening feedback mismatch")
            runner.log("empty_reopened",measured=current)
            lift,path=open_return_plan(runner,current)
        origin = runner.arm.measure(current)["gripping_point_mm"]
        for target in lift:
            if time.monotonic()>=runner.deadline:
                raise Stop("Vertical return timed out")
            check_board_offsets(board_offsets(reference,runner.stream.fresh()[0]))
            floor = runner.finger_gap(current)
            if not all(runner.finger_gap(q)>=floor and
                       math.dist(runner.arm.measure(q)["gripping_point_mm"][:2],origin[:2])<=6
                       for q in np.linspace(current,target,9)):
                raise Stop("Vertical return would lower the gripper")
            measured = runner.write(target,260)
            xy = runner.arm.measure(measured)["gripping_point_mm"][:2]
            if (max(abs(a-b) for a,b in zip(measured,target))>3 or not 27<=measured[5]<=42
                    or not runner.finger_gap(measured)>=floor or math.dist(xy,origin[:2])>6):
                raise Stop("Vertical return feedback outside pickup column")
            current = measured
        if lift:
            path = home_steps(current,runner.finger_gap,chunk=8)
        for target in path:
            if time.monotonic()>=runner.deadline:
                raise Stop("Return timed out")
            check_board_offsets(board_offsets(reference,runner.stream.fresh()[0]))
            if not all(runner.finger_gap(q)>=60 for q in np.linspace(current,target,12)):
                raise Stop("Return feedback left the elevated path")
            runner.transit_tag = "empty_home"
            measured = runner.write(target,270)
            if measured == current and max(abs(a-b) for a,b in zip(measured,target))>3:
                time.sleep(.18)
                measured=runner.rig.read()
                if measured==current and not STOP.exists() and time.monotonic()<runner.deadline:
                    check_board_offsets(board_offsets(reference,runner.stream.fresh()[0]))
                    runner.log("home_retry_unchanged",measured=current,target=target)
                    measured=runner.write(target,450)
            current = measured
            if (max(abs(a-b) for a,b in zip(measured,target))>3
                    or not 27<=measured[5]<=42 or not runner.finger_gap(measured)>=60):
                raise Stop("Return feedback outside limits")
        final = runner.rig.read()
        if max(abs(a-b) for a,b in zip(final,HOME))>3 or final[5]>32:
            raise Stop("Home pose not verified")
        check_board_offsets(board_offsets(reference,runner.stream.fresh()[0]))
        runner.log("result",home_verified=True,measured=final)
    finally:
        STOP.touch()
    return 0


def run(args):
    spec = load(args.annotations)
    if not spec.get("routes") or not spec["routes"][0].get("order"):
        raise Stop("No eligible pickup in this plan")
    order = spec["routes"][0]["order"]
    homing = order == ["home"]
    if homing and (args.command!="run" or set(spec)!={"routes","start_joints"}):
        raise Stop("Invalid return request")
    if not homing and order != fixed_order(order):
        raise Stop("Stale plan. Recalculate in paper, vinyl, plastic order.")
    if spec.get("require_prestart_review") is True:
        if time.time() > spec["queue_expires_unix_s"]:
            raise Stop("The queued scene observation has expired")
        if hashlib.sha256(args.before.read_bytes()).hexdigest() != spec["queue_photo_sha256"]:
            raise Stop("The queued scene image does not match the prepared plan")
    if spec.get("wrist_only") is True and (
            "host_capture" not in spec or spec.get("review_wrist_center") is not True
            or spec["routes"][0]["order"] != ["plastic"] or "resume_vinyl_release" in spec):
        raise Stop("Wrist-only observations require a dedicated host bottle plan")
    if "host_capture" in spec:
        capture = spec["host_capture"]
        if not 0 <= time.time() - capture["pi_time"] <= 120:
            raise Stop("Host observation expired or Pi clock changed")
        if hashlib.sha256(args.before.read_bytes()).hexdigest() != capture["sha256"]:
            raise Stop("Host reference image changed")
    # Paper-only empirical downstroke is not part of this process.
    auto.JOINT34_EXTRA_DEG = 0
    reference = cv2.imread(str(args.before))
    if reference is None:
        raise Stop("Plan image unreadable")
    parent = next(path for path in args.out.absolute().parents if path.is_dir())
    if shutil.disk_usage(parent).free < 768 * 1024**2:
        raise Stop("Archive completed recordings before starting a dual-camera trial")
    args.out.mkdir(parents=True, exist_ok=False)
    args.deadline = time.monotonic() + 360
    selected = spec["routes"][0]["order"][:args.limit]
    # The explicit launcher requested motion. Capture and validate while still stopped.
    name = selected[0]
    if len(selected) > 1:
        if len(set(selected)) != len(selected) or not set(selected).issubset(COLORS):
            raise Stop("A batch requires distinct, known materials")
        if any(key in spec for key in ("relocation", "resume_vinyl_release", "drop_pixel")):
            raise Stop("Recovery and custom landings require a single transfer")
        if "queue_expires_unix_s" in spec:
            raise Stop("Queued jobs are scoped to one transfer")
    wrist_folder = args.out / "wrist"
    wrist_folder.mkdir()
    # Return has no source or destination. The stream still records both cameras.
    source = [320,240] if homing else spec["objects"][name]
    observation_goal = source if homing else spec["relocation"]["pixel"] if "relocation" in spec else spec["pads"][COLORS[name]]
    with TransitRig() as rig, FrameStream(args.out, reference, source,
                                   observation_goal) as stream, FrameStream(
                                       wrist_folder, reference, source,
                                       observation_goal, wrist=True) as wrist:
        rig.capture = stream.capture
        runner = make_runner(args, rig, write_ok=True)
        runner.stream = stream
        runner.wrist = wrist
        runner.frames_by_name = {}
        runner.deadline = args.deadline
        # CSI auto white balance can change the apparent pad color during startup.
        warmup = time.monotonic() + 7
        while min(stream.index, wrist.index) < 45 and not stream.error and not wrist.error:
            if time.monotonic() >= warmup:
                break
            time.sleep(.05)
        try:
            if min(stream.index, wrist.index) < 45:
                raise Stop("Both cameras must stream stably before motion")
            if not STOP.exists():
                raise Stop("Expected the stop file before starting")
            initial = rig.read()
            if max(abs(a-b) for a,b in zip(initial, spec["start_joints"])) > 3:
                raise Stop(f"Start pose changed: {initial}")
            before, frame = runner.frame("preflight")
            if homing:
                return supervised_home(runner,reference,initial,before,frame)
            if "relocation" in spec and not same_patch(reference, before, spec["relocation"]["pixel"]):
                raise Stop("The reviewed random destination changed")
            for name in selected:
                if not same_patch(reference, before, spec["objects"][name]):
                    raise Stop(f"{name}: object changed since visual identification")
                if spec.get("resume_vinyl_release") is True:
                    if name != "vinyl" or not same_patch(reference, before, spec["visible_pad_corner"]):
                        raise Stop("The held vinyl or the red pad changed during recovery")
                elif "relocation" not in spec:
                    verify_pad(reference, before, COLORS[name], spec["pads"][COLORS[name]])
            if getattr(args, "command", None) == "preflight":
                runner.log("preflight_ok", joints=initial, ordered=selected, frame=frame)
                print(json.dumps({"preflight": selected, "joints": initial,
                                  "overhead": stream.index, "wrist": wrist.index}))
                return 0
            if len(selected) > 1 or "host_capture" in spec or spec.get("require_prestart_review") is True:
                name = selected[0]
                marker = STOP.stat().st_mtime_ns
                decision = runner.visual_gate("prestart", frame, stopped=True, material=name,
                                              pickup_px=spec["objects"][name], measured=initial, ordered=selected)
                if decision["action"] != "proceed" or decision.get("work_area_clear") is not True:
                    raise Stop("The staged trial needs a clear work area and an approved start")
                current, frame = runner.frame("prestart_recheck")
                location = spec["objects"][name]
                if not same_patch(before, current, location) or STOP.stat().st_mtime_ns != marker:
                    raise Stop("The scene or stop marker changed after start review")
                if "relocation" in spec:
                    if not same_patch(before, current, spec["relocation"]["pixel"]):
                        raise Stop("The random destination changed after start review")
                else:
                    verify_pad(before, current, COLORS[name], spec["pads"][COLORS[name]])
                for other in selected[1:]:
                    if not same_patch(before, current, spec["objects"][other]):
                        raise Stop(f"{other}: pickup changed after the batch review")
                    color = COLORS[other]
                    verify_pad(before, current, color, spec["pads"][color])
            runner.log("start", joints=initial, ordered=selected, frame=frame)
            runner.open_trace = [initial]
            STOP.unlink()
            try:
                execute(args, runner, reference, selected, spec)
            finally:
                STOP.touch()
        except Stop as error:
            runner.log("stopped", reason=str(error))
            return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "run"))
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--canvas-map", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args), indent=2))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
