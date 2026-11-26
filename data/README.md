# Dataset directory

The project generates `student_performance.csv` automatically when you run the training script and the file is missing.

To use your own dataset, place a CSV here or pass a custom path with `--data`. Required columns:

- `Study_hours`
- `Attendance`
- `Sleep_hours`
- `Internet_usage`
- `Gender`
- `City`
- `Result` (values: `Pass` or `Fail`)

Generated/user datasets are excluded from Git by `.gitignore`. Do not commit private student records.
