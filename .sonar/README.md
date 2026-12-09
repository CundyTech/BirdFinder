# SonarQube configuration

This folder contains the SonarQube project configuration and the LCOV path normalizer.

- `sonar-project.properties` — source, exclusion, and coverage-report configuration.
- `scripts/prepare-sonar-lcov.js` — converts Jest LCOV source paths to repository-root-relative paths for Windows and Linux.

Generate coverage from the repository root with:

```bash
make coverage
```

The GitHub Actions workflow remains in `../.github/workflows/sonarqube.yml`, as required by GitHub Actions, and passes this folder's properties file to the Sonar scanner.
