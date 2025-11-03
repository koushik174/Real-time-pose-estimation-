# Contributing to VisionForge

First off, thank you for considering contributing to VisionForge! It's people like you that make VisionForge such a great tool for the robotics and computer vision community.

## Code of Conduct

This project and everyone participating in it is governed by our commitment to creating a welcoming and inclusive environment. Please be respectful and constructive in all interactions.

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples** (code snippets, commands, etc.)
- **Describe the behavior you observed** and what you expected
- **Include screenshots** if relevant
- **System information**:
  - OS and version
  - CUDA version
  - TensorRT version
  - ROS2 version
  - GPU model

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion:

- **Use a clear and descriptive title**
- **Provide a detailed description** of the suggested enhancement
- **Explain why this enhancement would be useful**
- **List examples** of how the enhancement would be used
- **Specify if you're willing to implement** the enhancement

### Pull Requests

1. **Fork the repository** and create your branch from `develop`
2. **Make your changes** following our coding standards
3. **Add tests** for any new functionality
4. **Ensure all tests pass** (`colcon test`)
5. **Update documentation** if needed
6. **Format your code** (C++: clang-format, Python: black)
7. **Write a clear commit message** describing your changes
8. **Submit the pull request**

## Development Setup

### Prerequisites

- Ubuntu 22.04 LTS
- CUDA 11.8+
- TensorRT 8.5+
- ROS2 Humble

### Build Instructions

```bash
# Clone the repository
git clone https://github.com/yourusername/VisionForge.git
cd VisionForge

# Install dependencies
cd visionforge_perception
./scripts/install_dependencies.sh

# Build
source /opt/ros/humble/setup.bash
colcon build --symlink-install

# Source workspace
source install/setup.bash
```

### Running Tests

```bash
# Run all tests
colcon test

# Run specific test package
colcon test --packages-select visionforge_perception

# View test results
colcon test-result --verbose
```

## Coding Standards

### C++ Style

We follow the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with some modifications:

- **Indentation**: 4 spaces (no tabs)
- **Line length**: 100 characters
- **Naming**:
  - Classes: `PascalCase`
  - Functions: `camelCase`
  - Variables: `snake_case`
  - Constants: `UPPER_CASE`
  - Private members: `snake_case_` (trailing underscore)
- **Comments**: Doxygen-style for all public APIs
- **Headers**: Use `#pragma once` for header guards

### Python Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use `black` for formatting
- Use type hints where appropriate
- Add docstrings to all functions and classes

### CUDA Style

- Follow NVIDIA's CUDA best practices
- Use meaningful kernel names
- Add comments explaining thread indexing
- Include performance notes in comments

### Commit Messages

Use clear and meaningful commit messages:

```
[Component] Short description (50 chars or less)

More detailed explanation if needed. Wrap at 72 characters.

- Bullet points are okay
- Use present tense ("Add feature" not "Added feature")
- Reference issues: Fixes #123
```

Examples:
```
[CUDA] Add optimized NMS kernel for YOLOv8

Implemented custom CUDA kernel for Non-Maximum Suppression with
shared memory optimization. Achieves 3x speedup over CPU implementation.

Fixes #45
```

## Project Structure

```
visionforge_perception/
├── perception_pipeline/    # Main perception code
├── cuda_accelerators/      # CUDA kernels
├── ros2_interfaces/        # Custom ROS2 messages
├── calibration_tools/      # Calibration utilities
├── ml_models/             # Model files
├── visualization/         # Visualization code
├── docker/               # Docker configs
├── launch/              # Launch files
├── tests/               # Tests
└── docs/                # Documentation
```

## Testing Guidelines

### Unit Tests

- Write unit tests for all new functions
- Use Google Test for C++
- Use pytest for Python
- Aim for >80% code coverage

### Integration Tests

- Test complete workflows
- Include camera simulation
- Test ROS2 communication

### Performance Tests

- Benchmark critical paths
- Compare against baselines
- Document performance characteristics

## Documentation

### Code Documentation

- Use Doxygen for C++ code
- Use NumPy-style docstrings for Python
- Document all public APIs
- Include usage examples

### User Documentation

- Update README.md if adding features
- Add tutorials for new functionality
- Include command-line examples
- Provide configuration examples

## Review Process

1. **Automated checks** must pass:
   - Linting (clang-format, black)
   - Unit tests
   - Integration tests
   - Build verification

2. **Code review**:
   - At least one maintainer approval required
   - Address all review comments
   - Keep discussions constructive

3. **Merge**:
   - Squash commits if requested
   - Rebase on latest develop
   - Maintainer performs merge

## Release Process

We follow [Semantic Versioning](https://semver.org/):

- **MAJOR** version for incompatible API changes
- **MINOR** version for backwards-compatible functionality
- **PATCH** version for backwards-compatible bug fixes

## Getting Help

- **Documentation**: Check README.md and docs/
- **Issues**: Search existing issues
- **Discussions**: Use GitHub Discussions for questions
- **Community**: Join our Discord/Slack (links in README)

## Recognition

Contributors will be recognized in:
- CONTRIBUTORS.md file
- Release notes
- Project website

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to VisionForge!** 🚀
