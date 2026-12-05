# FC27 video test frames

This set contains 50 full-size 1280 × 720 PNGs from the recording in the parent folder. It uses the category names from `screenshots/` and adds `main_page` for the Main navigation bar. The [vision review notebook](../../fc27_vision_review.ipynb) contains the saved overlays and detected fields for all 50 frames.

| Folder | Frames | Visual cues and checks |
| --- | ---: | --- |
| `main_page` | 7 | The active tab is bright in the top navigation. Includes Transfers and five other tabs. |
| `transfer_market_landing` | 3 | Detect the Transfer Market landing page using the active Transfer Market subtab and the Search the Market button. |
| `player_search_filters` | 16 | Outlined filter tile or inner row. Labels cover the player name, all four price limits, and both Rarity subrows. |
| `search-window` | 10 | Highlighted keyboard key or player row, typed query, and visible player names and ratings in order. Includes an empty query and a scrolled result list. |
| `search_result_carousel` | 6 | Page number, selected card marked by corner brackets, card stats, and listing details. Covers Pages 1 and 2, different card indices, and active and expired listings. |
| `bid_dialog` | 2 | Highlighted row in Bidding Options. One Bid frame and one Buy Now frame. |
| `yes or no` | 3 | Centered message and stacked options. Includes Yes, No, and Continue searching. |
| `live search result` | 3 | New Items screen after purchase. Includes Keep Items, Quick Sell Now, and the quick-sell confirmation banner. |

## Comparing detector output

Read [manifest.json](manifest.json) and resolve each `frames[].path` relative to this folder. Use `category` for screen classification, `expected` for the manually transcribed values, and `regions` for manually placed rectangles around the relevant controls and text. Rectangles are `[left, top, right, bottom]` in source pixels with exclusive right and bottom edges. You can pass those coordinates directly to Pillow's `Image.crop`. Use the full video frame as the viewport.

`timestamp_ms` is the requested seek position. `source_pts` is the presentation timestamp of the decoded frame in units of 1/60,000 second. Filenames include the requested time in `MM-SS-mmm` format. Selected player indices are one-based within the visible list or carousel page. Prices are integer FUT Coins or the displayed string `ANY`. A `null` selection means that control has no focus. A `null` current bid corresponds to the dash shown in the listing. Query values omit the blinking cursor.

## Running the detector

Run these commands from the project root on Windows with the English (United States) OCR language installed. The Python dependencies are Pillow and NumPy.

```powershell
python -m pip install pillow numpy
python fc27_vision.py --image "video of game/test_frames/transfer_market_landing/fc27_00-23-000.png"
python fc27_vision.py --manifest "video of game/test_frames/manifest.json"
```

The [detector](../../fc27_vision.py) uses image pixels and OCR for inference. It reads the manifest only during evaluation. It returns the screen category, structured fields, and rectangles in a normalized 1280 × 720 game viewport. Use `--viewport LEFT TOP RIGHT BOTTOM` to specify the game area for a desktop screenshot with a different browser layout.

The evaluation reports screen accuracy, the number of frames where every annotated field agrees, and the number of selected-control boxes with at least 0.5 intersection-over-union. It also reports field accuracy after folding accents in player names. It exits with code 1 if any field differs under the case-insensitive comparison.

On these 50 video frames, all 50 categories and selected-control boxes passed. All fields agreed on 45 frames, or 49 with accents folded. The remaining discrepancy at **03:18** is in the dimmed player name and three prices while Rarity is selected. This is the set used to tune the detector.

## Timing notes

- **00:18** shows Club. For a Main frame with Transfers active, use [00:20.500](main_page/fc27_00-20-500.png).
- **00:23** shows the Transfer Market landing page with Transfer Market active. [00:23.000](transfer_market_landing/fc27_00-23-000.png)
- **02:11** still shows the results carousel. The Bid option is visible in the stable dialog at [02:11.500](bid_dialog/fc27_02-11-500.png).
