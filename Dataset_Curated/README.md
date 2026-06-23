# Curated Dataset

This dataset preserves the original non-reckless classes and rebuilds `Reckless_Aggressive` from sustained, pre-collision reckless samples only.

Cleaning rule for reckless candidates:

- Trim at the first `collision_detected=True` row.
- Remove an additional 50-row buffer before collision.
- Keep only files with sustained velocity and acceleration variability.
- Reject crash-like traces with high g-force, extreme roll, or impact spikes.

Accepted reckless files: 30

Accepted reckless rows: 13287

Accepted files:

- `current_helmet_data_session_10_20250908_163616_reckless_aggressive_town10hd_opt.csv` from `helmet_data_session_10_20250908_163616_reckless_aggressive_town10hd_opt.csv` (147 rows, 4.23s)
- `current_helmet_data_session_13_20250908_163806_reckless_aggressive_town10hd_opt.csv` from `helmet_data_session_13_20250908_163806_reckless_aggressive_town10hd_opt.csv` (219 rows, 6.54s)
- `current_helmet_data_session_14_20250908_163830_reckless_aggressive_town10hd_opt.csv` from `helmet_data_session_14_20250908_163830_reckless_aggressive_town10hd_opt.csv` (251 rows, 12.86s)
- `current_helmet_data_session_1_20250830_234614_reckless_aggressive_town05.csv` from `helmet_data_session_1_20250830_234614_reckless_aggressive_town05.csv` (461 rows, 14.60s)
- `current_helmet_data_session_2_20250908_175635_reckless_aggressive_town04.csv` from `helmet_data_session_2_20250908_175635_reckless_aggressive_town04.csv` (660 rows, 20.25s)
- `current_helmet_data_session_3_20250830_230346_reckless_aggressive_town10hd_opt.csv` from `helmet_data_session_3_20250830_230346_reckless_aggressive_town10hd_opt.csv` (229 rows, 7.26s)
- `current_helmet_data_session_5_20250830_230535_reckless_aggressive_town10hd_opt.csv` from `helmet_data_session_5_20250830_230535_reckless_aggressive_town10hd_opt.csv` (169 rows, 5.33s)
- `extra_helmet_data_session_13_20251009_074648_reckless_aggressive_town03.csv` from `helmet_data_session_13_20251009_074648_reckless_aggressive_town03.csv` (367 rows, 11.63s)
- `extra_helmet_data_session_15_20251009_082404_reckless_aggressive_town03.csv` from `helmet_data_session_15_20251009_082404_reckless_aggressive_town03.csv` (653 rows, 20.74s)
- `extra_helmet_data_session_16_20251009_082525_reckless_aggressive_town03.csv` from `helmet_data_session_16_20251009_082525_reckless_aggressive_town03.csv` (421 rows, 13.38s)
- `extra_helmet_data_session_16_20251009_085335_reckless_aggressive_town06.csv` from `helmet_data_session_16_20251009_085335_reckless_aggressive_town06.csv` (179 rows, 5.66s)
- `extra_helmet_data_session_17_20251009_082557_reckless_aggressive_town03.csv` from `helmet_data_session_17_20251009_082557_reckless_aggressive_town03.csv` (514 rows, 16.19s)
- `extra_helmet_data_session_18_20251009_085426_reckless_aggressive_town06.csv` from `helmet_data_session_18_20251009_085426_reckless_aggressive_town06.csv` (335 rows, 10.64s)
- `extra_helmet_data_session_19_20251009_085517_reckless_aggressive_town06.csv` from `helmet_data_session_19_20251009_085517_reckless_aggressive_town06.csv` (395 rows, 12.48s)
- `extra_helmet_data_session_1_20251009_073449_reckless_aggressive_town03.csv` from `helmet_data_session_1_20251009_073449_reckless_aggressive_town03.csv` (465 rows, 14.70s)
- `extra_helmet_data_session_1_20251009_082907_reckless_aggressive_town04.csv` from `helmet_data_session_1_20251009_082907_reckless_aggressive_town04.csv` (184 rows, 5.80s)
- `extra_helmet_data_session_1_20251009_083534_reckless_aggressive_town05.csv` from `helmet_data_session_1_20251009_083534_reckless_aggressive_town05.csv` (219 rows, 6.92s)
- `extra_helmet_data_session_1_20251009_084255_reckless_aggressive_town06.csv` from `helmet_data_session_1_20251009_084255_reckless_aggressive_town06.csv` (451 rows, 14.32s)
- `extra_helmet_data_session_22_20251009_085748_reckless_aggressive_town06.csv` from `helmet_data_session_22_20251009_085748_reckless_aggressive_town06.csv` (1083 rows, 34.52s)
- `extra_helmet_data_session_2_20251009_072919_reckless_aggressive_town03.csv` from `helmet_data_session_2_20251009_072919_reckless_aggressive_town03.csv` (579 rows, 18.26s)
- `extra_helmet_data_session_2_20251009_073543_reckless_aggressive_town03.csv` from `helmet_data_session_2_20251009_073543_reckless_aggressive_town03.csv` (317 rows, 10.05s)
- `extra_helmet_data_session_3_20251009_073058_reckless_aggressive_town03.csv` from `helmet_data_session_3_20251009_073058_reckless_aggressive_town03.csv` (488 rows, 15.44s)
- `extra_helmet_data_session_3_20251009_073810_reckless_aggressive_town03.csv` from `helmet_data_session_3_20251009_073810_reckless_aggressive_town03.csv` (275 rows, 8.70s)
- `extra_helmet_data_session_4_20251009_073246_reckless_aggressive_town03.csv` from `helmet_data_session_4_20251009_073246_reckless_aggressive_town03.csv` (393 rows, 12.44s)
- `extra_helmet_data_session_4_20251009_073852_reckless_aggressive_town03.csv` from `helmet_data_session_4_20251009_073852_reckless_aggressive_town03.csv` (536 rows, 17.04s)
- `extra_helmet_data_session_5_20251009_083758_reckless_aggressive_town05.csv` from `helmet_data_session_5_20251009_083758_reckless_aggressive_town05.csv` (473 rows, 15.02s)
- `extra_helmet_data_session_6_20251009_084530_reckless_aggressive_town06.csv` from `helmet_data_session_6_20251009_084530_reckless_aggressive_town06.csv` (355 rows, 11.31s)
- `extra_helmet_data_session_7_20251009_074308_reckless_aggressive_town03.csv` from `helmet_data_session_7_20251009_074308_reckless_aggressive_town03.csv` (1090 rows, 34.74s)
- `extra_helmet_data_session_7_20251009_083840_reckless_aggressive_town05.csv` from `helmet_data_session_7_20251009_083840_reckless_aggressive_town05.csv` (315 rows, 10.00s)
- `extra_helmet_data_session_8_20251009_083923_reckless_aggressive_town05.csv` from `helmet_data_session_8_20251009_083923_reckless_aggressive_town05.csv` (1064 rows, 33.84s)

Rejected files are listed in `reckless_curation_report.csv`.
Rejected reckless candidates: 19
