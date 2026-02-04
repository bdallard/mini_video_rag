"""
Automated deployment script for mini-videorag.

1. Reads the current version from mini_videorag/__init__.py
2. Fetches the latest version from TestPyPI
3. Auto-increments the version if needed
4. Updates the version file
5. Runs make publish-test

Usage:
    python scripts/auto_deploy.py [--dry-run] [--patch|--minor|--major]
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Tuple

try:
    import requests
except ImportError:
    print("❌ Error: 'requests' package is required")
    print("Install it with: pip install requests")
    sys.exit(1)


def get_current_version() -> str:
    """Read the current version from __init__.py."""
    init_file = Path("mini_videorag/__init__.py")
    
    if not init_file.exists():
        print(f"❌ Error: {init_file} not found")
        sys.exit(1)
    
    content = init_file.read_text()
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', content)
    
    if not match:
        print("❌ Error: Could not find __version__ in __init__.py")
        sys.exit(1)
    
    return match.group(1)


def get_pypi_version(package_name: str = "mini-videorag", use_testpypi: bool = True, verbose: bool = False) -> str | None:
    """Fetch the latest version from PyPI or TestPyPI."""
    if use_testpypi:
        url = f"https://test.pypi.org/pypi/{package_name}/json"
        registry_name = "TestPyPI"
    else:
        url = f"https://pypi.org/pypi/{package_name}/json"
        registry_name = "PyPI"
    
    if verbose:
        print(f"🔍 Fetching version from: {url}")
    
    try:
        response = requests.get(url, timeout=10)
        
        if verbose:
            print(f"   Response status: {response.status_code}")
        
        if response.status_code == 404:
            print(f"ℹ️  Package not found on {registry_name} (first publish?)")
            return None
        
        response.raise_for_status()
        data = response.json()
        version = data["info"]["version"]
        
        if verbose:
            print(f"   Found version: {version}")
            if "releases" in data:
                print(f"   Total releases: {len(data['releases'])}")
        
        return version
    
    except requests.RequestException as e:
        print(f"⚠️  Warning: Could not fetch {registry_name} version: {e}")
        if verbose:
            import traceback
            print(f"   Full error:\n{traceback.format_exc()}")
        return None


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse a semantic version string into (major, minor, patch)."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        print(f"❌ Error: Invalid version format: {version}")
        sys.exit(1)
    
    return tuple(map(int, match.groups()))


def increment_version(version: str, bump: str = "patch") -> str:
    """Increment the version based on bump type (patch, minor, major)."""
    major, minor, patch = parse_version(version)
    
    if bump == "major":
        return f"{major + 1}.0.0"
    elif bump == "minor":
        return f"{major}.{minor + 1}.0"
    else:  # patch
        return f"{major}.{minor}.{patch + 1}"


def update_version_file(new_version: str, verbose: bool = False) -> None:
    """Update the __init__.py file with the new version."""
    init_file = Path("mini_videorag/__init__.py")
    content = init_file.read_text()
    
    if verbose:
        print(f"📝 Reading {init_file}")
        old_match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', content)
        if old_match:
            print(f"   Old version string: {old_match.group(0)}")
    
    # Replace the version
    new_content = re.sub(
        r'__version__\s*=\s*["\'][^"\']+["\']',
        f'__version__ = "{new_version}"',
        content
    )
    
    if verbose:
        print(f"   New version string: __version__ = \"{new_version}\"")
        print(f"   Writing to {init_file}")
    
    init_file.write_text(new_content)
    print(f"✅ Updated version in {init_file}")


def run_publish_test(verbose: bool = False) -> bool:
    """Run make publish-test command."""
    print("\n📦 Running make publish-test...")
    
    if verbose:
        print("   Command: make publish-test")
        print("   This will: build → validate → publish to TestPyPI")
        print()
    
    try:
        result = subprocess.run(
            ["make", "publish-test"],
            check=True,
            capture_output=False
        )
        
        if verbose:
            print(f"\n   Process completed with return code: {result.returncode}")
        
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: make publish-test failed with code {e.returncode}")
        if verbose:
            print(f"   Command that failed: {' '.join(e.cmd)}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Automated deployment script for mini-videorag"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes"
    )
    parser.add_argument(
        "--patch",
        action="store_const",
        const="patch",
        dest="bump",
        default="patch",
        help="Increment patch version (default)"
    )
    parser.add_argument(
        "--minor",
        action="store_const",
        const="minor",
        dest="bump",
        help="Increment minor version"
    )
    parser.add_argument(
        "--major",
        action="store_const",
        const="major",
        dest="bump",
        help="Increment major version"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force version increment even if different from TestPyPI"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output for debugging"
    )
    parser.add_argument(
        "--skip-publish",
        action="store_true",
        help="Only update version, skip publish step (used for CI)"
    )
    parser.add_argument(
        "--use-pypi",
        action="store_true",
        help="Check against production PyPI instead of TestPyPI"
    )
    
    args = parser.parse_args()
    
    print("🚀 Mini-VideoRAG Automated Deployment")
    print("=" * 50)
    
    if args.verbose:
        print(f"🔧 Verbose mode enabled")
        print(f"   Bump type: {args.bump}")
        print(f"   Dry run: {args.dry_run}")
        print(f"   Force increment: {args.force}")
        print(f"   Skip publish: {args.skip_publish}")
        print(f"   Use PyPI: {args.use_pypi}")
        print()
    
    # Get current version
    current_version = get_current_version()
    print(f"📍 Current version: {current_version}")
    
    if args.verbose:
        print(f"   Read from: mini_videorag/__init__.py")
        print()
    
    # Get PyPI/TestPyPI version
    registry_name = "PyPI" if args.use_pypi else "TestPyPI"
    pypi_version = get_pypi_version(use_testpypi=not args.use_pypi, verbose=args.verbose)
    if pypi_version:
        print(f"🔍 {registry_name} version: {pypi_version}")
    
    # Determine if we need to increment
    needs_increment = False
    if pypi_version is None:
        print(f"ℹ️  First publish to {registry_name} - using current version")
        new_version = current_version
    elif current_version == pypi_version or args.force:
        if current_version == pypi_version:
            print(f"⚡ Versions match - auto-incrementing {args.bump} version")
        else:
            print(f"⚡ Force increment - bumping {args.bump} version")
        
        if args.verbose:
            print(f"   Incrementing: {current_version} → ", end="")
        
        new_version = increment_version(current_version, args.bump)
        needs_increment = True
        
        if args.verbose:
            print(f"{new_version}")
    else:
        # Current version is different (presumably newer)
        current_parsed = parse_version(current_version)
        pypi_parsed = parse_version(pypi_version)
        
        if args.verbose:
            print(f"🔍 Comparing versions:")
            print(f"   Current:     {current_version} → {current_parsed}")
            print(f"   {registry_name}: {pypi_version} → {pypi_parsed}")
        
        if current_parsed > pypi_parsed:
            print("✅ Current version is newer - using current version")
            new_version = current_version
        else:
            print(f"⚠️  Warning: Current version ({current_version}) is older than {registry_name} ({pypi_version})")
            print(f"⚡ Auto-incrementing from {registry_name} version")
            new_version = increment_version(pypi_version, args.bump)
            needs_increment = True
    
    print(f"📦 New version: {new_version}")
    print()
    
    if args.dry_run:
        print("🔍 DRY RUN MODE - No changes will be made")
        if needs_increment:
            print(f"   Would update version: {current_version} → {new_version}")
        if not args.skip_publish:
            print("   Would run: make publish-test")
        return 0
    
    # Update version if needed
    if needs_increment and new_version != current_version:
        print(f"📝 Updating version: {current_version} → {new_version}")
        update_version_file(new_version, verbose=args.verbose)
        print()
    
    # Skip publish if requested (for CI)
    if args.skip_publish:
        print("=" * 50)
        print("✅ Version update complete!")
        print(f"📦 Version set to: {new_version}")
        if needs_increment:
            print(f"   Updated from: {current_version}")
        print("⏭️  Skipping publish step (--skip-publish flag set)")
        return 0
    
    # Run publish-test
    if run_publish_test(verbose=args.verbose):
        print()
        print("=" * 50)
        print("✅ Deployment successful!")
        print(f"📦 Version {new_version} published to TestPyPI")
        print(f"🔗 https://test.pypi.org/project/mini-videorag/{new_version}/")
        print()
        print("📥 Test installation:")
        print(f"   pip install --index-url https://test.pypi.org/simple/ mini-videorag=={new_version}")
        return 0
    else:
        print()
        print("=" * 50)
        print("❌ Deployment failed!")
        if needs_increment:
            print("⚠️  Reverting version change...")
            update_version_file(current_version, verbose=args.verbose)
            print(f"✅ Reverted to version {current_version}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

