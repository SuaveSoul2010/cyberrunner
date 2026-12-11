import numpy as np
import cv2

from cyberrunner_state_estimation.core import gaussian_robust, masking


colors = [
    (255, 0, 255),
    (0, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
]

c_name = ["magenta", "green", "red", "yellow"]


class Detector:

    # Blue marker stickers under the desk lamp, white balance locked at
    # 4500 K: H 102-111, S ~170-240 (edges ~90+), V 76-91 on the shaded left
    # side and 200-240 on the lit right side. Blue-tinted background is
    # near-black (V ~5), hence V>=40. Marker selection in find_marker()
    # (sticker-sized blob nearest the expected position) handles the rest.
    # Daylight/auto-WB values were ((92, 112), (130, 255), (100, 255)).
    DEFAULT_HSV_CORNERS = (
        (100, 115),
        (120, 255),
        (40, 255),
    )

    DEFAULT_Q_CORNERS = 5
    DEFAULT_TH_CORNERS = 0.002

    # HSV values sampled from the actual blue ball, tuned for the desk lamp
    # with white balance locked at 4500 K (v4l2-ctl -d /dev/video0
    # -c white_balance_automatic=0). Under the lamp the ball reads H 93-111,
    # S 130-255, V 12-140 (dark: short auto exposure), while black walls and
    # holes read warm (H 0-19), so hue separates them and V can go low.
    DEFAULT_HSV_BALL = (
        (85, 112),   # Hue
        (120, 255),  # Saturation
        (5, 255),    # Value
    )
    # Daylight with auto white balance (no lamp): ball H 99-108, V 50-110 and
    # black read as dark blue (H 100-111, V<=30), so V had to separate them.
    DAYLIGHT_HSV_BALL = (
        (80, 115),
        (100, 255),
        (40, 255),
    )

    DEFAULT_Q_BALL = 6
    DEFAULT_TH_BALL = 10 ** (-4)

    DEFAULT_SIZE_CROP_CORNERS = 65 / 3
    DEFAULT_SIZE_CROP_BALL = 150 / 3

    DEFAULT_INIT_BALL_POS = np.array(
        [47, 330],
        dtype=np.float32
    )

    # ============================================================
    # Ball candidate filtering parameters
    # ============================================================

    # Adjust these after looking at BALL DEBUG output.
    MIN_BALL_AREA = 40
    # A full-search candidate needs more evidence than a candidate near a
    # previously tracked ball. This rejects isolated blue image noise and the
    # blue corner stickers (<=~60 px); the ball is ~130-200 px.
    MIN_INITIAL_BALL_AREA = 80
    MAX_BALL_AREA = 1500

    # Expected ball shape.
    MIN_ASPECT_RATIO = 0.60
    MAX_ASPECT_RATIO = 1.67
    MIN_BALL_CIRCULARITY = 0.65
    MIN_BALL_FILL_RATIO = 0.45

    # How far the ball may move between consecutive frames.
    # This is in image pixels.
    MAX_BALL_JUMP = 100.0
    MAX_BALL_MISS_STREAK = 3

    # Morphological cleanup kernel.
    MORPH_KERNEL_SIZE = 3

    # ============================================================

    MAX_CORNER_MISS_STREAK = 10

    def __init__(
        self,
        markers,
        hsv_params_corners: list = DEFAULT_HSV_CORNERS,
        q_corners: float = DEFAULT_Q_CORNERS,
        th_corners: float = DEFAULT_TH_CORNERS,
        hsv_params_ball: list = DEFAULT_HSV_BALL,
        q_ball: float = DEFAULT_Q_BALL,
        th_ball: float = DEFAULT_TH_BALL,
        ball_init_pos: np.ndarray = DEFAULT_INIT_BALL_POS,
        corner_subimage_half_size=25,
        show_subimages=False,
    ):

        self.hsv_params_corners = hsv_params_corners
        self.q_corners = q_corners
        self.th_corners = th_corners

        self.hsv_params_ball = hsv_params_ball
        self.q_ball = q_ball
        self.th_ball = th_ball

        self.ball_pos = None
        self.corners = None

        self.corners_miss_streak = 0
        self.corners_missing = True

        self.show_subimages = show_subimages

        self.fixed_corners = None
        self.is_ball_found = False
        self.ball_miss_streak = 0

        self.corner_subimage_half_size = corner_subimage_half_size

        corners = np.repeat(
            np.expand_dims(
                np.asarray(markers)[:, ::-1],
                axis=1
            ),
            2,
            axis=1
        )

        corners[:, 0] -= self.corner_subimage_half_size
        corners[:, 1] += self.corner_subimage_half_size

        self.default_coords_subimages_corners = corners.astype(int)

        self.default_coords_subimage_ball = (
            self.default_coords_subimages_corners[3, 0],
            self.default_coords_subimages_corners[1, 1],
        )

    # ============================================================
    # GENERAL FRAME PROCESSING
    # ============================================================

    def process_frame(self, frame):

        corners = self.detect_corners(frame)

        ball = self.detect_ball(
            frame,
            show_rectangle=True
        )

        return corners, ball

    # ============================================================
    # CROPPING
    # ============================================================

    def get_cropped(
        self,
        im: np.ndarray,
        pos: np.ndarray,
        h_p: float,
        w_p: float
    ):

        h, w = im.shape[:2]

        ul_x = min(
            h - 1,
            max(0, int(pos[0] - h_p / 2))
        )

        ul_y = min(
            w - 1,
            max(0, int(pos[1] - w_p / 2))
        )

        dr_x = min(
            h,
            max(0, int(pos[0] + h_p / 2))
        )

        dr_y = min(
            w,
            max(0, int(pos[1] + w_p / 2))
        )

        im_cropped = im[
            ul_x:dr_x,
            ul_y:dr_y
        ]

        ul = np.array(
            [ul_x, ul_y],
            dtype=np.int32
        )

        dr = np.array(
            [dr_x, dr_y],
            dtype=np.int32
        )

        return im_cropped, ul, dr

    def predictive_cropping_corners(
        self,
        im: np.ndarray
    ):

        h_p = Detector.DEFAULT_SIZE_CROP_CORNERS
        w_p = Detector.DEFAULT_SIZE_CROP_CORNERS

        subimgs = []
        subcoords = []

        for i in range(4):

            subimg, ul, dr = self.get_cropped(
                im,
                self.corners[i, :],
                h_p,
                w_p
            )

            subimgs.append(subimg)
            subcoords.append((ul, dr))

        return subimgs, subcoords

    def predictive_cropping_ball(
        self,
        im: np.ndarray,
        draw: bool = False
    ):

        if self.ball_pos is None:
            return None, None

        if not np.all(
            np.isfinite(self.ball_pos)
        ):
            return None, None

        h_p = Detector.DEFAULT_SIZE_CROP_BALL
        w_p = Detector.DEFAULT_SIZE_CROP_BALL

        im_cropped, ul, dr = self.get_cropped(
            im,
            self.ball_pos,
            h_p,
            w_p
        )

        if draw:

            cv2.rectangle(
                im,
                tuple(ul[::-1]),
                tuple(dr[::-1]),
                (0, 255, 0),
                1
            )

        return im_cropped, ul

    # ============================================================
    # CORNER UTILITIES
    # ============================================================

    def is_ball_in_corner(self):

        if self.ball_pos is None:
            return None

        if not np.all(
            np.isfinite(self.ball_pos)
        ):
            return None

        if (
            self.ball_pos[0] < 100
            and self.ball_pos[1] < 200
        ):
            return 3

        if (
            self.ball_pos[0] < 100
            and self.ball_pos[1] > 450
        ):
            return 2

        if (
            self.ball_pos[0] > 300
            and self.ball_pos[1] > 450
        ):
            return 1

        if (
            self.ball_pos[0] > 300
            and self.ball_pos[1] < 200
        ):
            return 0

        return None

    # ============================================================
    # DEFAULT CORNER SUBIMAGES
    # ============================================================

    def get_default_subimages_corners(
        self,
        im: np.ndarray,
        show: bool = False
    ):

        if show:

            for c in self.default_coords_subimages_corners:

                cv2.rectangle(
                    im,
                    tuple(c[0][::-1]),
                    tuple(c[1][::-1]),
                    (0, 0, 255),
                    1
                )

        subimages = [

            im[
                cs[0][0]:cs[1][0],
                cs[0][1]:cs[1][1]
            ]

            for cs in self.default_coords_subimages_corners
        ]

        return (
            subimages,
            self.default_coords_subimages_corners
        )

    # ============================================================
    # CORNER DETECTION
    # ============================================================

    def detect_corners(
        self,
        frame
    ):

        corners = np.zeros(
            (4, 2),
            dtype=np.float32
        )

        if (
            self.corners is None
            or self.corners_missing
        ):

            (
                cropped_corners_imgs,
                subcoords_corners_imgs
            ) = self.get_default_subimages_corners(
                frame
            )

        else:

            (
                cropped_corners_imgs,
                subcoords_corners_imgs
            ) = self.predictive_cropping_corners(
                frame
            )

        missing = False

        for i, sub_im in enumerate(
            cropped_corners_imgs
        ):

            corners[i, :], found = self.detect_corner(
                sub_im,
                i,
                subcoords_corners_imgs[i][0]
            )

            if (
                not found
                and self.corners is not None
            ):

                corners[i, :] = self.corners[i, :]

            missing = (
                missing
                or not found
            )

        if missing:

            self.corners_miss_streak += 1

        else:

            self.corners_miss_streak = 0

        self.corners_missing = (
            self.corners_miss_streak
            > Detector.MAX_CORNER_MISS_STREAK
        )

        self.corners = corners

        return corners

    def detect_corner(
        self,
        sub_im: np.ndarray,
        i: int,
        coords_ul_sub_im: np.ndarray
    ):

        sub_masked, mask = masking.mask_hsv(
            sub_im,
            self.hsv_params_corners
        )

        c_local, found = Detector.find_marker(mask)

        c = (
            coords_ul_sub_im
            + c_local
        ).astype(np.float32)

        return c, found

    # Sticker blobs are ~25-75 px; carpet / tinted-frame blobs are larger
    # and irregular.
    MIN_MARKER_AREA = 6
    MAX_MARKER_AREA = 150
    MIN_MARKER_CIRCULARITY = 0.4

    @staticmethod
    def find_marker(mask: np.ndarray):
        """Centroid (row, col) of the sticker-like blob nearest the window
        centre. Replaces "largest blob in the window", which picked the blue
        carpet or blue-tinted frame whenever they entered the window."""

        h, w = mask.shape[:2]
        centre = np.array([(h - 1) / 2.0, (w - 1) / 2.0])

        contours = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]

        best, best_d = None, np.inf

        for contour in contours:

            area = cv2.contourArea(contour)

            if not (
                Detector.MIN_MARKER_AREA <= area <= Detector.MAX_MARKER_AREA
            ):
                continue

            perimeter = cv2.arcLength(contour, True)

            if perimeter <= 0:
                continue

            if (
                4.0 * np.pi * area / perimeter ** 2
                < Detector.MIN_MARKER_CIRCULARITY
            ):
                continue

            M = cv2.moments(contour)

            if M["m00"] == 0:
                continue

            c = np.array([M["m01"] / M["m00"], M["m10"] / M["m00"]])
            d = np.linalg.norm(c - centre)

            if d < best_d:
                best, best_d = c, d

        if best is None:
            return centre.astype(np.float32), False

        return best.astype(np.float32), True

    # ============================================================
    # BALL DETECTION
    # ============================================================

    MARKER_MASK_RADIUS = 10
    # A ball candidate may lie at most this many pixels outside the polygon
    # spanned by the four board markers (the markers sit on the frame
    # corners, so the playing field is inside it).
    BOARD_POLYGON_MARGIN = 5.0

    def _mask_markers(self, img: np.ndarray):

        for pts in (self.corners, self.fixed_corners):

            if pts is None:
                continue

            for p in pts:

                if np.all(np.isfinite(p)):

                    cv2.circle(
                        img,
                        tuple(np.round(p).astype(int)[::-1]),
                        Detector.MARKER_MASK_RADIUS,
                        (0, 0, 0),
                        -1
                    )

    def _is_on_board(self, pos_rc: np.ndarray) -> bool:

        if self.corners is None or not np.all(np.isfinite(self.corners)):
            return True  # cannot tell; do not reject

        poly = self.corners[:, ::-1].astype(np.float32).reshape(-1, 1, 2)

        return cv2.pointPolygonTest(
            poly,
            (float(pos_rc[1]), float(pos_rc[0])),
            True
        ) >= -Detector.BOARD_POLYGON_MARGIN

    def detect_ball(
        self,
        im: np.ndarray,
        show_rectangle: bool = False,
        mask_corner: bool = False,
        mask_initial: bool = True,
    ):

        detection_im = im.copy()

        # Black out the blue marker stickers in BOTH search and tracking
        # mode. They pass the ball colour filter, and a ~45 px sticker also
        # passes MIN_BALL_AREA while tracking, so once the ball fell into a
        # hole near a corner the tracker latched onto the sticker for good.
        if mask_initial:
            self._mask_markers(detection_im)

        # --------------------------------------------------------
        # 1. If we already know where the ball is, crop around it.
        # --------------------------------------------------------

        using_predictive_crop = False

        if self.is_ball_found:

            if mask_corner:

                corner_ball = self.is_ball_in_corner()

                if corner_ball is not None:

                    cv2.circle(
                        detection_im,
                        tuple(
                            self.corners[
                                corner_ball,
                                :
                            ].astype(int)[::-1]
                        ),
                        10,
                        (0, 0, 0),
                        -1
                    )

            (
                cropped_ball_im,
                coords_ul_cropped_img
            ) = self.predictive_cropping_ball(
                detection_im,
                draw=show_rectangle
            )

            if cropped_ball_im is not None:

                using_predictive_crop = True

            else:

                self.is_ball_found = False

        # --------------------------------------------------------
        # 2. If tracking failed, use the initial search region.
        # --------------------------------------------------------

        if not self.is_ball_found:

            ul, dr = (
                self.default_coords_subimage_ball
            )

            cropped_ball_im = detection_im[
                ul[0]:dr[0],
                ul[1]:dr[1],
                :
            ]

            coords_ul_cropped_img = ul

        # --------------------------------------------------------
        # 3. HSV threshold.
        # --------------------------------------------------------

        sub_masked, mask = masking.mask_hsv(
            cropped_ball_im,
            self.hsv_params_ball
        )

        # --------------------------------------------------------
        # 4. Morphological cleanup.
        # --------------------------------------------------------

        kernel = np.ones(
            (
                Detector.MORPH_KERNEL_SIZE,
                Detector.MORPH_KERNEL_SIZE
            ),
            dtype=np.uint8
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # --------------------------------------------------------
        # 5. Find connected components.
        # --------------------------------------------------------

        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                mask,
                connectivity=8
            )
        )

        candidates = []

        for i in range(1, num_labels):

            x, y, w, h, area = stats[i]

            # Area filtering. A small tracked ball is plausible, but a small
            # blob found during a full search is usually background noise.
            min_area = (
                Detector.MIN_BALL_AREA
                if using_predictive_crop
                else Detector.MIN_INITIAL_BALL_AREA
            )

            if area < min_area:

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected "
                    f"area={area} < "
                    f"{min_area}"
                )

                continue

            if area > Detector.MAX_BALL_AREA:

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected "
                    f"area={area} > "
                    f"{Detector.MAX_BALL_AREA}"
                )

                continue

            # Shape filtering.
            aspect_ratio = w / max(h, 1)

            if (
                aspect_ratio
                < Detector.MIN_ASPECT_RATIO
                or
                aspect_ratio
                > Detector.MAX_ASPECT_RATIO
            ):

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected "
                    f"aspect={aspect_ratio:.2f}"
                )

                continue

            component_mask = np.where(labels == i, 255, 0).astype(np.uint8)
            contours, _ = cv2.findContours(
                component_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(contour, True)
            circularity = (
                4.0 * np.pi * cv2.contourArea(contour) / (perimeter ** 2)
                if perimeter > 0
                else 0.0
            )
            fill_ratio = area / float(w * h)

            if circularity < Detector.MIN_BALL_CIRCULARITY:

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected "
                    f"circularity={circularity:.2f}"
                )

                continue

            if fill_ratio < Detector.MIN_BALL_FILL_RATIO:

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected "
                    f"fill={fill_ratio:.2f}"
                )

                continue

            centroid_local = centroids[i]

            # OpenCV centroid is (x, y).
            # Our project coordinates are (row, column) = (y, x).
            candidate_local = np.array(
                [
                    centroid_local[1],
                    centroid_local[0]
                ],
                dtype=np.float32
            )

            candidate_global = (
                coords_ul_cropped_img
                + candidate_local
            )

            if not self._is_on_board(candidate_global):

                print(
                    f"BALL DEBUG | "
                    f"candidate {i}: rejected off-board at "
                    f"({candidate_global[0]:.1f}, {candidate_global[1]:.1f})"
                )

                continue

            candidates.append(
                {
                    "label": i,
                    "area": area,
                    "width": w,
                    "height": h,
                    "aspect_ratio": aspect_ratio,
                    "circularity": circularity,
                    "fill_ratio": fill_ratio,
                    "local": candidate_local,
                    "global": candidate_global,
                }
            )

            print(
                f"BALL DEBUG | "
                f"candidate {i}: "
                f"area={area}, "
                f"size={w}x{h}, "
                f"aspect={aspect_ratio:.2f}, "
                f"circularity={circularity:.2f}, "
                f"fill={fill_ratio:.2f}, "
                f"position="
                f"({candidate_global[0]:.1f}, "
                f"{candidate_global[1]:.1f})"
            )

        # --------------------------------------------------------
        # 6. If no valid candidate exists, detection failed.
        # --------------------------------------------------------

        if len(candidates) == 0:

            print(
                "BALL DEBUG | "
                "NO VALID BALL CANDIDATES"
            )

            if using_predictive_crop:

                self.ball_miss_streak += 1

                if self.ball_miss_streak < Detector.MAX_BALL_MISS_STREAK:

                    print(
                        f"BALL DEBUG | retaining tracking crop after miss "
                        f"{self.ball_miss_streak}/"
                        f"{Detector.MAX_BALL_MISS_STREAK}"
                    )

                    return np.array(
                        [np.nan, np.nan],
                        dtype=np.float32
                    )

            self.is_ball_found = False

            self.ball_miss_streak = 0

            self.ball_pos = np.array(
                [np.nan, np.nan],
                dtype=np.float32
            )

            if self.show_subimages:

                cv2.imshow(
                    "Ball Crop",
                    cropped_ball_im
                )

                cv2.imshow(
                    "Ball Mask",
                    mask
                )

                cv2.waitKey(1)

            return self.ball_pos

        # --------------------------------------------------------
        # 7. Select candidate.
        # --------------------------------------------------------

        if self.ball_pos is not None and np.all(
            np.isfinite(self.ball_pos)
        ):

            previous_position = self.ball_pos.copy()

            distances = np.array(
                [
                    np.linalg.norm(
                        candidate["global"]
                        - previous_position
                    )
                    for candidate in candidates
                ]
            )

            nearest_index = np.argmin(
                distances
            )

            nearest_distance = distances[
                nearest_index
            ]

            # If the nearest candidate is reasonably close,
            # trust temporal consistency.
            if (
                using_predictive_crop
                and nearest_distance
                <= Detector.MAX_BALL_JUMP
            ):

                best_candidate = candidates[
                    nearest_index
                ]

                print(
                    f"BALL DEBUG | "
                    f"selected nearest candidate "
                    f"distance={nearest_distance:.2f}"
                )

            else:

                if using_predictive_crop:

                    print(
                        f"BALL DEBUG | rejected nearest candidate "
                        f"distance={nearest_distance:.2f} > "
                        f"{Detector.MAX_BALL_JUMP:.2f}"
                    )

                    self.ball_miss_streak += 1

                    if self.ball_miss_streak < Detector.MAX_BALL_MISS_STREAK:

                        return np.array(
                            [np.nan, np.nan],
                            dtype=np.float32
                        )

                    self.is_ball_found = False

                    self.ball_miss_streak = 0

                    self.ball_pos = np.array(
                        [np.nan, np.nan],
                        dtype=np.float32
                    )

                    return self.ball_pos

                # If we have no reliable previous position,
                # select the largest candidate.
                best_candidate = max(
                    candidates,
                    key=lambda candidate:
                    candidate["area"]
                )

                print(
                    "BALL DEBUG | "
                    "selected largest valid candidate"
                )

        else:

            best_candidate = max(
                candidates,
                key=lambda candidate:
                candidate["area"]
            )

        # --------------------------------------------------------
        # 8. Store selected ball position.
        # --------------------------------------------------------

        self.ball_pos = best_candidate[
            "global"
        ].astype(np.float32)

        self.is_ball_found = True

        self.ball_miss_streak = 0

        print(
            "BALL DEBUG | "
            "DETECTED at "
            f"({self.ball_pos[0]:.2f}, "
            f"{self.ball_pos[1]:.2f})"
        )

        # --------------------------------------------------------
        # 9. Visualization.
        # --------------------------------------------------------

        if self.show_subimages:

            display = cropped_ball_im.copy()

            selected_local = best_candidate[
                "local"
            ]

            selected_x = int(
                round(selected_local[1])
            )

            selected_y = int(
                round(selected_local[0])
            )

            cv2.drawMarker(
                display,
                (
                    selected_x,
                    selected_y
                ),
                (0, 0, 255),
                cv2.MARKER_TILTED_CROSS,
                10,
                2
            )

            cv2.imshow(
                "Ball Crop",
                display
            )

            cv2.imshow(
                "Ball Mask",
                mask
            )

            cv2.waitKey(1)

        return self.ball_pos

    # ============================================================
    # DRAWING
    # ============================================================

    def draw_corners(
        self,
        frame: np.ndarray
    ):

        if self.corners is None:
            return

        for i in range(
            self.corners.shape[0]
        ):

            if not np.all(
                np.isfinite(
                    self.corners[i]
                )
            ):

                continue

            cv2.drawMarker(
                frame,
                (
                    round(
                        self.corners[i, 1]
                    ),
                    round(
                        self.corners[i, 0]
                    )
                ),
                colors[i],
                cv2.MARKER_TILTED_CROSS,
                5,
                1
            )

    def draw_ball(
        self,
        frame: np.ndarray
    ):

        if self.ball_pos is None:
            return

        if not np.all(
            np.isfinite(
                self.ball_pos
            )
        ):

            return

        cv2.drawMarker(
            frame,
            tuple(
                np.round(
                    self.ball_pos
                ).astype(int)[::-1]
            ),
            (0, 0, 255),
            cv2.MARKER_TILTED_CROSS,
            5,
            1
        )

    # ============================================================
    # RESET
    # ============================================================

    def reset(
        self,
        ball_pos_init: np.ndarray = DEFAULT_INIT_BALL_POS
    ):

        self.corners = None

        self.ball_pos = np.array(
            ball_pos_init,
            dtype=np.float32
        ).copy()

        self.is_ball_found = False

        self.ball_miss_streak = 0

        self.corners_missing = True

        self.corners_miss_streak = 0


class DetectorFixedPts(Detector):

    def __init__(
        self,
        markers,
        show_subimages: bool = True
    ):

        # Same stickers as the board markers; the old (43-140, 125-255,
        # 40-255) band also matched the navy carpet next to markers 0 and 3.
        hsv_corners = Detector.DEFAULT_HSV_CORNERS

        super().__init__(
            markers,
            hsv_params_corners=hsv_corners,
            corner_subimage_half_size=12,
            show_subimages=show_subimages,
        )

    def detect_corner(
        self,
        sub_im: np.ndarray,
        i: int,
        coords_ul_sub_im: np.ndarray
    ):

        sub_masked, mask = masking.mask_hsv(
            sub_im,
            self.hsv_params_corners
        )

        c_local, blob_found = Detector.find_marker(mask)

        if not blob_found:

            h, w = sub_im.shape[:2]

            c_local = np.array(
                [
                    h / 2.0,
                    w / 2.0
                ],
                dtype=np.float32
            )

            print(
                f"Warning: unable to refine fixed corner "
                f"{i + 1}, using approximate position."
            )

        c = (
            coords_ul_sub_im
            + c_local
        ).astype(np.float32)

        return c, blob_found
