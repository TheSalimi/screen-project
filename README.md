# FC27 screenshot vision

This project identifies FC27 Ultimate Team screens from screenshots, locates the active control, and reads visible values with Windows OCR. It includes a review notebook with annotated screenshots, zoomed detection regions, and the detector's output for all 50 labeled frames.

| Screen | What the detector returns |
| --- | --- |
| Main menu | Active tab, including Transfers |
| Transfer Market landing | Active Transfers subtab |
| Player search filters | Selected filter and subfilter, player name, and four price limits |
| Search Name dialog | Typed query, selected letter or player row, and visible player names and ratings |
| Search results carousel | Page number, selected card index, player details, and listing values |
| Bidding Options | Selected option, available options, and Bid and Buy Now amounts |
| Confirmation popup | Message, options, and selected option |
| New Items | Highlighted section, item counts, and quick-sell amount or confirmation |

## View the saved results

Extract the ZIP and open [fc27_vision_review.ipynb](fc27_vision_review.ipynb) in VS Code with the Jupyter extension or in a Jupyter notebook viewer. The notebook includes the outputs for all eight categories, so you can inspect the overlays and tables immediately. Each section shows the detector's readings and highlights differences from the manual labels.

## Run the detector on Windows

Use Windows with Windows PowerShell, Python 3.12, and the English (United States) Windows OCR language installed. Open PowerShell in the extracted project folder and install the Python dependencies.

```powershell
python -m pip install pillow numpy
```

Run the detector on the included Transfer Market screenshot.

```powershell
python fc27_vision.py --image "video of game/test_frames/transfer_market_landing/fc27_00-23-000.png"
```

The JSON output should show `transfer_market_landing` as the category and `Transfer Market` as the active tab. The `regions` object gives pixel rectangles in the normalized 1280 × 720 game viewport, in `[left, top, right, bottom]` order.

To try your own screenshot, pass its image path to `--image`. A full-game 16:9 screenshot is the simplest input. For a desktop screenshot, use `--viewport LEFT TOP RIGHT BOTTOM` with the game area's coordinates in the original image. The detector resizes that area to 1280 × 720 and uses the FC27 layout to locate fields. HUD scaling, a different aspect ratio, compression, or camera photos can affect accuracy.

To refresh the notebook outputs, open it from the project folder, select the Python environment where you installed the dependencies, and choose **Run All**.

## Evaluate all 50 test frames

```powershell
python fc27_vision.py --manifest "video of game/test_frames/manifest.json"
```

The report compares predictions with [manual labels](video%20of%20game/test_frames/manifest.json) and lists each differing field. The recorded development results are **50/50** screen classifications, **50/50** selected controls at 0.50 intersection-over-union or higher, and **45/50** frames with every annotated field matching. The full-field count rises to **49/50** when accents in player names are folded. At 03:18, OCR misses the dimmed player name and three prices. The evaluation exits with code `1` when it finds differences, so that exit code is expected for this dataset.

## Project files

- [fc27_vision_review.ipynb](fc27_vision_review.ipynb) contains the visual review and evaluation.
- [fc27_vision.py](fc27_vision.py), [vision_ocr.py](vision_ocr.py), and [windows_ocr.ps1](windows_ocr.ps1) provide the detector and its local OCR backend.
- [video of game](video%20of%20game/) contains the source recording, [timing notes](video%20of%20game/video%20timing.md), and the [labeled test set](video%20of%20game/test_frames/README.md).
- [screenshots](screenshots/) contains the original reference images grouped by screen category.

Keep these files and folders together in the ZIP so the notebook can find its code and test frames after extraction.
