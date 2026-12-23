# Contributing

The most useful thing you can send is a result. Run WickTrim on a model, and open an issue with the `report.json` it wrote,
whether it won or lost. Say which card or processor you used.

For code:

1. Run the checks: `python -m pytest` at the top, and `cargo test --lib` in `gui/`.
2. Open a pull request that says what changed, how you tested it and what you could not test.
3. A change to the method needs a measured comparison at the same bytes, with the numbers in the pull request. A claim nobody has
   tested is written as "unproven in our lab, as we have yet to test".

The method's scripts live here, in `src/wicktrim/scripts/`, and this is their only home: the program, our own runs and our other
projects use these. They started in [Bob](https://github.com/MouseWurX/Bob); their history up to 22 December 2026 is there, in
[`app/model-lab/forge/pod`](https://github.com/MouseWurX/Bob/tree/ec64894ba6223351f53a36bc6bd41a1127ce882e/app/model-lab/forge/pod) at commit `ec64894b`.
If you rename a function that [docs/method-to-code.md](docs/method-to-code.md) names, change it there too: a test checks.

Don't put keys, personal details or paths from your computer in a file: a test looks for them.
