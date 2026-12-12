# Contributing Guidelines

Thank you for your interest in contributing to **Cloud Dynasty · SignBridge**!

## How to Contribute

1. **Fork the repository.**
2. **Clone your fork:**
   ```bash
   git clone https://github.com/<your-username>/signbridge-sign-language-recognition.git
   cd signbridge-sign-language-recognition
   ```
3. **Create a new branch:**
   ```bash
   git checkout -b feat/your-feature-name
   ```
4. **Make your changes** cleanly inside `src/signbridge/`, `src/client/`, `server.ts`, or documentation.
5. **Test your changes:**
   ```bash
   npm test
   npm run lint
   npm run build
   ```
6. **Commit your changes** with a clear, descriptive commit message.
7. **Open a Pull Request** explaining what changed, why, and how it was verified.

## Code Guidelines

- Write clean and readable TypeScript code with explicit types.
- Follow existing modular conventions (`src/signbridge/` for ML & governance logic, `src/client/` for React UI, `server.ts` for Express API).
- Maintain strict scientific honesty: never label synthetic fixtures (`HS_*`, `DYN_*`, `B*`) as authentic Indian Sign Language (ISL) data or report unmeasured telemetry.
- Keep user privacy intact: never store or upload raw webcam video frames, and never weaken consent or open-license governance gates.
- Add comments where necessary for non-obvious geometry or ML logic.
- Update documentation (`README.md`, `FAQ.md`, `docs/`) when adding or changing endpoints or behavior.
- Always run `npm test`, `npm run lint`, and `npm run build` before submitting changes.

## Reporting Issues

Use GitHub Issues (and the [Bug Report template](./.github/ISSUE_TEMPLATE/bug_report.md)) to report bugs, build failures, or suggest features.

Thank you for helping improve **Cloud Dynasty · SignBridge**!
