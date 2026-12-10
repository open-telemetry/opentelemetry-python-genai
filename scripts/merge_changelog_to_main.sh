#!/bin/bash

# This script copies release notes for the current version from CHANGELOG.md file
# and stores them in a temporary file for later use in the release workflow

# This script is called from the finalize step of the release workflows
# (see .github/workflows/_release-finalize.yml).

set -ev

# patch releases come from backport branches, so the version is not in main's CHANGELOG.md yet

# copy the portion above the top-most release, not including the heading
sed -n "0,/^## Version /{ /^## Version /!p }" ${CHANGELOG} > /tmp/CHANGELOG.md

# add the heading
date=$(gh release view $RELEASE_TAG --json publishedAt --jq .publishedAt | sed 's/T.*//')
echo "## Version ${VERSION} ($date)" >> /tmp/CHANGELOG.md

# copy the release notes
cat /tmp/CHANGELOG_SECTION.md >> /tmp/CHANGELOG.md

# copy the portion starting from the top-most release
sed -n "/^## Version /,\$p" ${CHANGELOG} >> /tmp/CHANGELOG.md

# update the real CHANGELOG.md
cp /tmp/CHANGELOG.md ${CHANGELOG}

# remove any changelog fragments on main that were included in this release section
changelog_dir="$(dirname "${CHANGELOG}")/.changelog"
if [[ -d "$changelog_dir" && -f /tmp/CHANGELOG_SECTION.md ]]; then
    for fragment in "$changelog_dir"/*; do
        if [[ -f "$fragment" ]]; then
            frag_name=$(basename "$fragment")
            if [[ "$frag_name" != .* ]]; then
                pr_num="${frag_name%%.*}"
                if grep -Fq "[#${pr_num}]" /tmp/CHANGELOG_SECTION.md; then
                    rm -f -- "$fragment"
                fi
            fi
        fi
    done
fi