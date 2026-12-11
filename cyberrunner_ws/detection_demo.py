import cv2
import numpy as np

from cyberrunner_state_estimation.core.estimation_pipeline import EstimationPipeline


def main():
    # Open default camera (change index if needed)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera (index 0).")

    # Use existing estimation pipeline; it already draws ball + corners
    pipeline = EstimationPipeline(
        fps=55.0,
        estimator="FiniteDiff",
        FiniteDiff_mean_steps=4,
        print_measurements=False,
        show_image=True,  # this makes it draw the detected ball on the frame
        do_anim_3d=False,
        viewpoint="top",
        show_subimages_detector=False,
    )

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        # Run the existing pipeline; it will:
        #  - detect corners and ball
        #  - draw a circle where it thinks the ball is
        #  - show the annotated frame in an OpenCV window
        try:
            pipeline.estimate(frame)
        except Exception as e:
            # If detection fails for a frame, just report and continue
            print(f"Estimation error on frame: {e}")

        # Also allow quitting from this loop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

