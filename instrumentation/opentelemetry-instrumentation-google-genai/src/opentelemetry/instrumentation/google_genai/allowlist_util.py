# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
from collections.abc import Iterable


def _parse_env_list(s: str) -> set[str]:
    result: set[str] = set()
    for entry in s.split(","):
        stripped_entry = entry.strip()
        if not stripped_entry:
            continue
        result.add(stripped_entry)
    return result


class _CompoundMatcher:
    def __init__(self, entries: set[str]) -> None:
        self._match_all = "*" in entries
        self._entries = entries
        self._regex_matcher: re.Pattern[str] | None = None
        regex_entries: list[str] = []
        for entry in entries:
            if "*" not in entry:
                continue
            if entry == "*":
                continue
            entry = entry.replace("[", "\\[")
            entry = entry.replace("]", "\\]")
            entry = entry.replace(".", "\\.")
            entry = entry.replace("*", ".*")
            regex_entries.append(f"({entry})")
        if regex_entries:
            joined_regex = "|".join(regex_entries)
            regex_str = f"^({joined_regex})$"
            self._regex_matcher = re.compile(regex_str)

    @property
    def match_all(self) -> bool:
        return self._match_all

    def matches(self, x: str) -> bool:
        if self._match_all:
            return True
        if x in self._entries:
            return True
        if (self._regex_matcher is not None) and (
            self._regex_matcher.fullmatch(x)
        ):
            return True
        return False


class AllowList:
    def __init__(
        self,
        includes: Iterable[str] | None = None,
        excludes: Iterable[str] | None = None,
    ) -> None:
        self._includes = _CompoundMatcher(set(includes or []))
        self._excludes = _CompoundMatcher(set(excludes or []))
        assert (not self._includes.match_all) or (
            not self._excludes.match_all
        ), "Can't have '*' in both includes and excludes."

    def allowed(self, x: str) -> bool:
        if self._excludes.match_all:
            return self._includes.matches(x)
        if self._includes.match_all:
            return not self._excludes.matches(x)
        return self._includes.matches(x) and not self._excludes.matches(x)

    @staticmethod
    def from_env(
        includes_env_var: str, excludes_env_var: str | None = None
    ) -> AllowList:
        includes = _parse_env_list(os.getenv(includes_env_var) or "")
        excludes: set[str] = set()
        if excludes_env_var:
            excludes = _parse_env_list(os.getenv(excludes_env_var) or "")
        return AllowList(includes=includes, excludes=excludes)
