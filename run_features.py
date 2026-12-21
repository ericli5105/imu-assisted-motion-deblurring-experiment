from pathlib import Path

import cv2
import pandas as pd

from src.features import (
    detect_features,
    match_features,
    estimate_homography,
    evaluate_features,
    visualize_matches,
)

PREPROCESSED_DIR = Path("results/preprocessing/frames")
DEEPBLIND_DIR = Path("results/deepblind_sensor_logger")
DEEPGYRO_DIR = Path("results/deepgyro_sensor_logger")
OUTPUT_DIR = Path("results/features")
ALGORITHMS = ["SIFT", "ORB"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = sorted(
        path for path in PREPROCESSED_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    if len(frames) < 2:
        raise ValueError("At least two frames are required.")

    reference = cv2.imread(str(frames[0]))
    if reference is None:
        raise ValueError("Failed to load reference image.")

    print(f"Reference image: {frames[0].name}")

    methods = {
        "blurred": PREPROCESSED_DIR,
        "deepblind": DEEPBLIND_DIR,
        "deepgyro": DEEPGYRO_DIR,
    }

    results = []

    for algorithm in ALGORITHMS:
        print(f"\n===== {algorithm} =====")

        for method, directory in methods.items():
            print(f"\n--- {method} ---")
            output_dir = OUTPUT_DIR / algorithm / method
            output_dir.mkdir(parents=True, exist_ok=True)

            for frame in frames[1:]:
                image_path = directory / frame.name
                image = cv2.imread(str(image_path))

                if image is None:
                    print(f"Failed to load: {image_path}")
                    continue

                # Evaluate and store numerical metrics.
                metrics = evaluate_features(reference, image, algorithm)
                results.append({
                    "method": method,
                    "image": frame.name,
                    **metrics,
                })

                print(f"\nImage: {frame.name}")
                for key, value in metrics.items():
                    print(f"  {key}: {value}")

                # Detect and match features for visualization.
                kp1, desc1 = detect_features(reference, algorithm)
                kp2, desc2 = detect_features(image, algorithm)
                matches = match_features(desc1, desc2, algorithm)
                homography, inlier_mask = estimate_homography(kp1, kp2, matches)

                visualization = visualize_matches(
                    reference, image, kp1, kp2, matches
                )
                cv2.imwrite(
                    str(output_dir / f"{frame.stem}_matches.jpg"),
                    visualization,
                )

                if homography is not None and inlier_mask is not None:
                    visualization = visualize_matches(
                        reference, image, kp1, kp2, matches, inlier_mask
                    )
                    cv2.imwrite(
                        str(output_dir / f"{frame.stem}_inliers.jpg"),
                        visualization,
                    )

    if not results:
        print("No image pairs were evaluated; no CSV files were generated.")
        return

    # Save individual frame results.
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_DIR / "feature_metrics.csv", index=False)

    # Summarize only frames available for all methods, for a fair comparison.
    counts = df.groupby(["algorithm", "image"])["method"].transform("nunique")
    comparable = df[counts == len(methods)].copy()
    if len(comparable) != len(df):
        print("Warning: incomplete image pairs excluded from summary; raw CSV retains all results.")
    if comparable.empty:
        print("No common image pairs across all methods; no summary generated.")
        return

    # Calculate average metrics for each algorithm and method.
    grouped = comparable.groupby(["algorithm", "method"], sort=False)
    summary = grouped[[
        "keypoints2", "num_matches", "num_inliers",
        "inlier_ratio", "homography_success",
    ]].mean()
    summary["num_pairs"] = grouped.size()

    # Convert ratios to percentages.
    summary["inlier_ratio"] *= 100
    summary["homography_success"] *= 100
    summary = summary.rename(columns={
        "keypoints2": "avg_keypoints",
        "num_matches": "avg_matches",
        "num_inliers": "avg_inliers",
        "inlier_ratio": "avg_inlier_ratio_pct",
        "homography_success": "homography_success_pct",
    })
    summary.to_csv(OUTPUT_DIR / "feature_summary.csv")

    print("\n===== Feature summary =====")
    print(summary.round(2).to_string())
    print(f"\nCSV files saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
