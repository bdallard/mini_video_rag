# Scripts

Utility scripts for development and deployment.

## 🚀 Deployment

### `auto_deploy.py`

Automated deployment script that handles version management and publishing to TestPyPI.

**Features:**
- ✅ Automatically checks current version against TestPyPI
- ✅ Auto-increments version if needed
- ✅ Updates `mini_videorag/__init__.py` 
- ✅ Runs full build and publish pipeline
- ✅ Reverts changes if deployment fails

**Usage:**

```bash
python scripts/auto_deploy.py --major

# Force version increment even if versions differ
python scripts/auto_deploy.py --force

# Enable verbose output for debugging
python scripts/auto_deploy.py --verbose
# OR use short flag
python scripts/auto_deploy.py -v

# Combine options
python scripts/auto_deploy.py --dry-run --verbose --minor

# CI mode - only update version, skip publish
python scripts/auto_deploy.py --skip-publish

# Check against production PyPI instead of TestPyPI
python scripts/auto_deploy.py --use-pypi --skip-publish
```

**How it works:**

1. **Read current version** from `mini_videorag/__init__.py`
2. **Fetch latest version** from TestPyPI
3. **Compare versions:**
   - If same → auto-increment patch/minor/major
   - If current is newer → use current version
   - If current is older → warn and increment from TestPyPI version
4. **Update version file** with new version
5. **Run** `make publish-test` (build + validate + publish)
6. **Revert** version changes if deployment fails

**Additional Options:**

- **`--verbose` / `-v`**: See detailed information about:
  - HTTP requests to PyPI/TestPyPI API
  - Version parsing and comparison
  - File operations and changes
  - Build process details
  - Full error traces

- **`--skip-publish`**: Only update version, skip the publish step
  - Useful for CI/CD pipelines where build and publish are separate steps
  - Used in GitHub Actions workflows

- **`--use-pypi`**: Check against production PyPI instead of TestPyPI
  - By default, checks TestPyPI
  - Use this flag when deploying to production PyPI

**Requirements:**

```bash
pip install requests
```

## 🛠️ Development Utilities

### `clear_gpu_cache.py`

Clears GPU cache and memory to free up resources during development.

### `inspect_lancedb.py`

Utility to inspect and debug LanceDB vector store contents.

### `quick_debug.py`

Quick debugging script for testing specific components.

### Shell Scripts

- **`start-dev.sh`**: Start development environment with all services
- **`stop-dev.sh`**: Stop development environment

## 📚 Related Documentation

- [PyPI Publishing Guide](../docs/PYPI_PUBLISHING_GUIDE.md)
- [Contributing Guidelines](../CONTRIBUTING.md)

