# Contributing

The most useful thing you can send is a result. Run WickTrim on a model, and open an issue with the `report.json` it wrote,
whether it won or lost. Say which card or processor you used.

For code:

1. Run the checks: `python -m pytest` at the top, and `cargo test --lib` in `gui/`.
2. Open a pull request that says what changed, how you tested it and what you could not test.
3. A change to the method needs a measured comparison at the same bytes, with the numbers in the pull request. A claim nobody has
   tested is written as "unproven in our lab, as we have yet to test".

The method's scripts in `src/wicktrim/scripts/` are still developed in [Bob](https://github.com/MouseWurX/Bob) and copied here with
`tools/sync_scripts.py`. Changes to them are welcome here too; we carry them back.

Don't put keys, personal details or paths from your computer in a file: a test looks for them.
