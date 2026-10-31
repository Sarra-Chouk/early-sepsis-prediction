# Course code conventions

- Keep implementations simple, procedural and easy to explain in a data science course.
- Use functions and ordinary dictionaries. Do not define custom classes or dataclasses.
- Use explicit loops instead of list, dictionary or set comprehensions and generator expressions.
- Add detailed function docstrings explaining purpose, inputs, outputs and relevant methodological decisions. Give modules and test functions descriptive docstrings too.
- Library objects such as sklearn estimators and Matplotlib axes can still be used.
- Preserve the vendored official PhysioNet scorer byte for byte, including its license; its checksums verify the reference implementation.
- Preserve leakage safeguards and run the synthetic test suite after implementation changes.
