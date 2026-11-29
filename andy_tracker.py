
import cv2
import numpy as np
import mss
import pygetwindow as gw


class AndyTracker:
    def __init__(self):
        self.sct = mss.mss()
        self.verbose = False # Set to True for detailed logging
        self.target_name = None
        self.template = None
        self.template_gray = None
        self.bbox = None
        self.tracker = None

        self.tracker_type = "CSRT"

        self.orb = cv2.ORB_create(
            nfeatures=6000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            fastThreshold=10
        )

        self.matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING
        )

        self.reference_keypoints = None
        self.reference_descriptors = None

        self.lost_frames = 0
        self.last_confidence = 0.0
        self.last_mode = "INITIALIZING"
        self.last_valid = False

        # Conservative validation settings.
        self.csrt_threshold = 0.58
        self.template_threshold = 0.76
        self.template_min_scale = 0.20
        self.template_max_scale = 1.80
        self.template_scale_steps = 25

        self.orb_min_matches = 20
        self.orb_min_inliers = 12
        self.orb_min_inlier_ratio = 0.50

        self.debug = True
        self.debug_window = "Andy Tracker Debug"

    def log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def capture(self):

        windows = gw.getWindowsWithTitle("Rec Room")

        if not windows:
            raise RuntimeError("Rec Room window not found.")

        window = windows[0]

        if window.width <= 0 or window.height <= 0:
            raise RuntimeError("Invalid Rec Room window dimensions.")

        monitor = {
            "left": window.left,
            "top": window.top,
            "width": window.width,
            "height": window.height
        }

        frame = np.array(self.sct.grab(monitor))

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGRA2BGR
        )

        self.frame_size = (frame.shape[1], frame.shape[0])

        return frame



    def create_tracker(self):
        if self.tracker_type == "CSRT":
            return cv2.legacy.TrackerCSRT_create()

        if self.tracker_type == "KCF":
            return cv2.legacy.TrackerKCF_create()

        raise ValueError("Unsupported tracker type.")

    def initialize_tracker(self, frame, bbox):
        self.tracker = self.create_tracker()
        self.tracker.init(frame, tuple(map(float, bbox)))

        # Diagnostic: update using the exact initialization frame
        test_tracker = self.create_tracker()
        test_tracker.init(frame, tuple(map(float, bbox)))

        success, candidate = test_tracker.update(frame)

    def center(self):
        if self.bbox is None:
            return None

        x, y, width, height = self.bbox

        return (
            int(x + width / 2),
            int(y + height / 2)
        )

    def initialize(self, name, bbox):
        frame = self.capture()

        x, y, width, height = map(int, bbox)

        if width <= 0 or height <= 0:
            raise ValueError("Invalid target dimensions.")

        frame_height, frame_width = frame.shape[:2]

        if (
            x < 0 or y < 0 or
            x + width > frame_width or
            y + height > frame_height
        ):
            raise ValueError("Selection outside screen.")

        self.template = frame[
            y:y + height,
            x:x + width
        ].copy()
        hsv = cv2.cvtColor(self.template, cv2.COLOR_BGR2HSV)

        for row_y in range(0, hsv.shape[0], 20):
            row = hsv[row_y:row_y+20]
            neutral = (row[:, :, 1] < 65) & (row[:, :, 2] > 120)
            orange = (row[:, :, 0] < 25) & (row[:, :, 1] > 100)

            log(
                f"Y={row_y:3}: "
                f"neutral={neutral.mean():.2%}, "
                f"orange={orange.mean():.2%}"
            )

        self.template_gray = cv2.cvtColor(
            self.template,
            cv2.COLOR_BGR2GRAY
        )

        # Measure bright, low-saturation pixels (likely white wall).
        template_hsv = cv2.cvtColor(
            self.template,
            cv2.COLOR_BGR2HSV
        )

        neutral_wall_mask = (
            (template_hsv[:, :, 1] < 65) &
            (template_hsv[:, :, 2] > 120)
        )

        self.reference_wall_ratio = (
            cv2.countNonZero(
                neutral_wall_mask.astype(np.uint8)
            ) / neutral_wall_mask.size
        )

        log(
            f"[CONTEXT] Reference neutral/bright ratio: "
            f"{self.reference_wall_ratio:.3f}"
        )

        self.bbox = (x, y, width, height)
        log("[INIT] Original bbox:", self.bbox)
        log("[INIT] Original center:", (
            self.bbox[0] + self.bbox[2] // 2,
            self.bbox[1] + self.bbox[3] // 2
        ))

        self.target_name = name

        self.reference_keypoints, self.reference_descriptors = (
            self.orb.detectAndCompute(
                self.template_gray,
                None
            )
        )

        self.initialize_tracker(frame, self.bbox)
        self.init_frame = frame.copy()

        self.lost_frames = 0
        self.last_confidence = 1.0
        self.last_mode = "INITIALIZED"
        self.last_valid = True

        feature_count = (
            len(self.reference_keypoints)
            if self.reference_keypoints is not None
            else 0
        )

        log(f"[TRACKER] Acquired {name} at {self.center()}")
        log(f"[TRACKER] Reference features: {feature_count}")

        return True

    def valid_bbox(self, bbox, frame):
        x, y, width, height = map(float, bbox)

        frame_height, frame_width = frame.shape[:2]

        if width < 8 or height < 8:
            return False

        if (
            x < 0 or y < 0 or
            x + width > frame_width or
            y + height > frame_height
        ):
            return False

        original_width = self.template.shape[1]
        original_height = self.template.shape[0]

        area_ratio = (
            width * height
        ) / (
            original_width * original_height
        )

        return 0.04 <= area_ratio <= 4.0

    
    def appearance_score(self, frame, bbox):
        x, y, width, height = map(int, bbox)

        crop = frame[y:y + height, x:x + width]

        if crop.size == 0:
            return 0.0

        resized = cv2.resize(
            crop,
            (self.template.shape[1], self.template.shape[0])
        )

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # Structural similarity: compare actual visual details.
        correlation = cv2.matchTemplate(
            gray,
            self.template_gray,
            cv2.TM_CCOEFF_NORMED
        )[0][0]

        if not np.isfinite(correlation):
            return 0.0

        gray_score = max(0.0, float(correlation))

        # Color is now only a supporting signal.
        current_hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        template_hsv = cv2.cvtColor(self.template, cv2.COLOR_BGR2HSV)

        current_hist = cv2.calcHist(
            [current_hsv], [0, 1], None,
            [30, 32], [0, 180, 0, 256]
        )

        template_hist = cv2.calcHist(
            [template_hsv], [0, 1], None,
            [30, 32], [0, 180, 0, 256]
        )

        cv2.normalize(current_hist, current_hist, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(template_hist, template_hist, 0, 1, cv2.NORM_MINMAX)

        histogram_score = cv2.compareHist(
            current_hist,
            template_hist,
            cv2.HISTCMP_CORREL
        )

        if not np.isfinite(histogram_score):
            histogram_score = 0.0

        histogram_score = max(0.0, float(histogram_score))

        score = 0.85 * gray_score + 0.15 * histogram_score

        return score


    
    def recover_orb(self, frame):
        if self.reference_descriptors is None:
            log("[ORB] No reference descriptors available.")
            return None

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        keypoints, descriptors = self.orb.detectAndCompute(
            gray,
            None
        )

        current_features = (
            len(keypoints) if keypoints is not None else 0
        )

        reference_features = (
            len(self.reference_keypoints)
            if self.reference_keypoints is not None
            else 0
        )

        log(
            f"[ORB] Features | Reference: {reference_features} "
            f"| Current frame: {current_features}"
        )

        if descriptors is None or len(descriptors) < 2:
            log("[ORB] Rejected: insufficient current descriptors.")
            return None

        matches = self.matcher.knnMatch(
            self.reference_descriptors,
            descriptors,
            k=2
        )

        good_matches = []

        for pair in matches:
            if len(pair) < 2:
                continue

            first, second = pair

            if first.distance < 0.70 * second.distance:
                good_matches.append(first)

        log(
            f"[ORB] Good matches: {len(good_matches)} "
            f"| Required: {self.orb_min_matches}"
        )

        if len(good_matches) < self.orb_min_matches:
            log("[ORB] Rejected: not enough good matches.")
            return None

        source_points = np.float32([
            self.reference_keypoints[m.queryIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        destination_points = np.float32([
            keypoints[m.trainIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        homography, mask = cv2.findHomography(
            source_points,
            destination_points,
            cv2.RANSAC,
            4.0
        )

        if homography is None or mask is None:
            log("[ORB] Rejected: homography estimation failed.")
            return None

        inliers = int(mask.sum())
        inlier_ratio = inliers / len(good_matches)

        log(
            f"[ORB] Inliers: {inliers} "
            f"| Ratio: {inlier_ratio:.3f}"
        )

        if inliers < self.orb_min_inliers:
            log("[ORB] Rejected: too few inliers.")
            return None

        if inlier_ratio < self.orb_min_inlier_ratio:
            log("[ORB] Rejected: inlier ratio too low.")
            return None

        inlier_points = source_points[mask.ravel() == 1]

        spread = cv2.boundingRect(inlier_points)

        spread_area = spread[2] * spread[3]

        reference_area = (
            self.template.shape[1] *
            self.template.shape[0]
        )

        coverage = spread_area / reference_area

        log(f"[ORB] Reference feature coverage: {coverage:.3f}")

        if coverage < 0.08:
            log("[ORB] Rejected: matches are too concentrated.")
            return None

        height, width = self.template_gray.shape

        corners = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ]).reshape(-1, 1, 2)

        transformed = cv2.perspectiveTransform(
            corners,
            homography
        )

        log(
            "[ORB] Transformed corners:",
            np.round(transformed.reshape(-1, 2), 1).tolist()
        )

        log(
            "[ORB] Bounding box:",
            cv2.boundingRect(transformed)
        )

        if not cv2.isContourConvex(transformed.astype(np.float32)):
            log("[ORB] Rejected: invalid transformed shape.")
            return None

        x, y, box_width, box_height = cv2.boundingRect(
            transformed
        )

        bbox = (
            x,
            y,
            box_width,
            box_height
        )

        if not self.valid_bbox(bbox, frame):
            log("[ORB] Rejected: bounding box is invalid.")
            return None

        # Measure bright, low-saturation pixels in candidate.
        candidate = frame[
            y:y + box_height,
            x:x + box_width
        ]

        candidate_hsv = cv2.cvtColor(
            candidate,
            cv2.COLOR_BGR2HSV
        )

        candidate_wall_mask = (
            (candidate_hsv[:, :, 1] < 65) &
            (candidate_hsv[:, :, 2] > 120)
        )

        candidate_wall_ratio = (
            cv2.countNonZero(
                candidate_wall_mask.astype(np.uint8)
            ) / candidate_wall_mask.size
        )

        # Diagnostic context comparison
        candidate = frame[
            y:y + box_height,
            x:x + box_width
        ]

        if candidate.size > 0:
            candidate_hsv = cv2.cvtColor(
                candidate,
                cv2.COLOR_BGR2HSV
            )

            candidate_wall_mask = (
                (candidate_hsv[:, :, 1] < 65) &
                (candidate_hsv[:, :, 2] > 120)
            )

            candidate_wall_ratio = (
                cv2.countNonZero(
                    candidate_wall_mask.astype(np.uint8)
                ) / candidate_wall_mask.size
            )

            context_difference = abs(
                self.reference_wall_ratio - candidate_wall_ratio
            )

            if context_difference > 0.020:
                log(
                    f"[ORB] Rejected: context mismatch "
                    f"(difference: {context_difference:.3f})"
                )
                return None

            context_status = (
                "SIMILAR"
                if context_difference <= 0.08
                else "DIFFERENT"
            )

            log(
                f"[CONTEXT] Reference: {self.reference_wall_ratio:.3f} | "
                f"Candidate: {candidate_wall_ratio:.3f} | "
                f"Difference: {context_difference:.3f} | "
                f"{context_status}"
            )

        confidence = (
            0.65 * inlier_ratio +
            0.35 * min(1.0, inliers / 30.0)
        )

        log(
            f"[ORB] SUCCESS | Matches: {len(good_matches)} "
            f"| Inliers: {inliers} "
            f"| Confidence: {confidence:.3f}"
        )

        return {
            "bbox": bbox,
            "confidence": confidence,
            "inliers": inliers,
            "matches": len(good_matches)
        }


    

    def recover_template(self, frame):
        frame_gray = cv2.cvtColor(
            frame,
            cv2 .COLOR_BGR2GRAY
        )

        frame_height, frame_width = frame_gray.shape

        template_height, template_width = (
            self.template_gray.shape
        )

        best = None

        # Search from very small to enlarged versions.
        scales = np.geomspace(
            self.template_min_scale,
            self.template_max_scale,
            self.template_scale_steps
        )

        for scale in scales:
            width = int(template_width * scale)
            height = int(template_height * scale)

            if (
                width < 8 or height < 8 or
                width > frame_width or height > frame_height
            ):
                continue

            resized_template = cv2.resize(
                self.template_gray,
                (width, height),
                interpolation=(
                    cv2.INTER_AREA if scale < 1.0
                    else cv2.INTER_CUBIC
                )
            )

            result = cv2.matchTemplate(
                frame_gray,
                resized_template,
                cv2.TM_CCOEFF_NORMED
            )

            _, confidence, _, location = (
                cv2.minMaxLoc(result)
            )

            confidence = float(confidence)

            if best is None or confidence > best["confidence"]:
                best = {
                    "bbox": (
                        location[0],
                        location[1],
                        width,
                        height
                    ),
                    "confidence": confidence,
                    "scale": float(scale)
                }

        if best is None:
            return None

        log(
            f"[TRACKER] Template best match: "
            f"{best['confidence']:.3f} "
            f"| Scale: {best['scale']:.2f}"
        )

        if best["confidence"] < self.template_threshold:
            return None

        if not self.valid_bbox(best["bbox"], frame):
            return None

        return best


    def reacquire(self, frame, bbox, mode, confidence):
        bbox = tuple(map(int, bbox))

        # Update the tracker only after recovery is accepted.
        self.initialize_tracker(frame, bbox)

        self.bbox = bbox
        self.lost_frames = 0
        self.last_confidence = confidence
        self.last_mode = mode
        self.last_valid = True

        log(
            f"[TRACKER] Reacquired using {mode}: "
            f"{self.center()} | Confidence: {confidence:.3f}"
        )

        return self.result(True, mode, confidence)

    def result(self, valid, mode, confidence):
        return {
            "name": self.target_name,
            "center": self.center(),
            "bbox": self.bbox,
            "confidence": confidence,
            "valid": valid,
            "mode": mode,
            "frame_size": getattr(self, "frame_size", None)
        }

    def draw_debug(self, frame):
        display = frame.copy()

        if self.bbox is not None:
            x, y, width, height = self.bbox

            if self.last_valid:
                color = (0, 220, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(
                display,
                (x, y),
                (x + width, y + height),
                color,
                3
            )

            if self.last_valid:
                center = self.center()

                cv2.circle(
                    display,
                    center,
                    6,
                    (0, 255, 255),
                    -1
                )

        status = (
            "TRACKING" if self.last_valid
            else "LOST - SEARCHING"
        )

        cv2.putText(
            display,
            f"{self.target_name}: {status}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if self.last_valid else (0, 0, 255),
            2
        )

        cv2.putText(
            display,
            f"Method: {self.last_mode} | "
            f"Confidence: {self.last_confidence:.3f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        small_debug = cv2.resize(
            display,
            (1366, 768),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            self.debug_window,
            small_debug
        )

        cv2.waitKey(1)

    def track(self):
        if self.tracker is None or self.bbox is None:
            log("[TRACKER] No target acquired.")
            return None

        frame = self.capture()

        if hasattr(self, "init_frame"):
            log("[FRAME DIFF CHECK] Init shape:", self.init_frame.shape)
            log("[FRAME DIFF CHECK] Current shape:", frame.shape)

            if self.init_frame.shape == frame.shape:
                diff = cv2.absdiff(self.init_frame, frame)
                gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

                x, y, w, h = self.bbox
                roi_diff = gray_diff[y:y+h, x:x+w]

        # Only update CSRT when the previous frame was valid.
        if self.last_valid:
            success, candidate = self.tracker.update(frame)
            if success:
                log(
                    "[CSRT RAW]",
                    tuple(map(int, candidate)),
                    "center:",
                    (
                        int(candidate[0] + candidate[2] / 2),
                        int(candidate[1] + candidate[3] / 2)
                    )
                )
            else:
                log("[CSRT RAW] Update failed")

            if success and self.valid_bbox(candidate, frame):
                score = self.appearance_score(
                    frame,
                    candidate
                )

                if score >= self.csrt_threshold:
                    self.bbox = tuple(map(int, candidate))
                    self.last_confidence = score
                    self.last_mode = self.tracker_type
                    self.last_valid = True
                    self.lost_frames = 0

                    result = self.result(
                        True,
                        self.tracker_type,
                        score
                    )

                    if self.debug:
                        self.draw_debug(frame)

                    return result

        self.lost_frames += 1

        log(
            f"[TRACKER] Tracking uncertain. "
            f"Recovery attempt: {self.lost_frames}"
        )

        # Recovery 1: strong feature-based identification.
        orb_result = self.recover_orb(frame)

        if orb_result is not None:
            result = self.reacquire(
                frame,
                orb_result["bbox"],
                "ORB",
                orb_result["confidence"]
            )

            if self.debug:
                self.draw_debug(frame)

            return result

        # Recovery 2: full-screen multi-scale template search.
        template_result = self.recover_template(frame)

        if template_result is not None:
            result = self.reacquire(
                frame,
                template_result["bbox"],
                "TEMPLATE",
                template_result["confidence"]
            )

            if self.debug:
                self.draw_debug(frame)

            return result

        # Keep the last confirmed location.
        self.last_valid = False
        self.last_mode = "LOST"
        self.last_confidence = 0.0

        log("[TRACKER] Target not confirmed.")

        if self.debug:
            self.draw_debug(frame)

        return self.result(
            False,
            "LOST",
            0.0
        )

    def select_target(self, name="Test Object"):
        frame = self.capture()

        # Fit selection preview within a 1800x1000 area
        max_width = 1800
        max_height = 1000

        scale = min(
            max_width / frame.shape[1],
            max_height / frame.shape[0],
            1.0
        )

        preview_width = int(frame.shape[1] * scale)
        preview_height = int(frame.shape[0] * scale)

        preview = cv2.resize(
            frame,
            (preview_width, preview_height),
            interpolation=cv2.INTER_AREA
        )

        window_name = "Andy - Select Target"

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, preview_width, preview_height)

        # Move this window to the second monitor manually if needed
        cv2.imshow(window_name, preview)

        roi = cv2.selectROI(
            window_name,
            preview,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyWindow(window_name)

        x, y, w, h = roi
        

        if w == 0 or h == 0:
            log("[TRACKER] Selection cancelled.")
            return False

        # Convert preview coordinates back to original capture coordinates
        x = round(x * frame.shape[1] / preview_width)
        y = round(y * frame.shape[0] / preview_height)
        w = round(w * frame.shape[1] / preview_width)
        h = round(h * frame.shape[0] / preview_height)

        log("[TRACKER] Original-resolution selection:", (x, y, w, h))

        self.initialize(name, (x, y, w, h))
        return True

    def close(self):
        cv2.destroyAllWindows()
        self.sct.close()
