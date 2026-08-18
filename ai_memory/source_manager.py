from __future__ import annotations

import hashlib
import os
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import requests
from pydantic import HttpUrl

from .ontology import SourceMetadata, SourceType


class SourceManager:
    """
    Handles ingestion of raw artifacts and tracking of source metadata.

    Currently supports GitHub Issues + comments using the public REST API.
    """

    def __init__(
        self,
        github_token: Optional[str] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self._session = session or requests.Session()
        self._github_token = github_token or os.getenv("GITHUB_TOKEN")
        if self._github_token:
            self._session.headers.update({"Authorization": f"token {self._github_token}"})
        self._session.headers.update({"Accept": "application/vnd.github+json"})

    # --- Public API ------------------------------------------------------

    def ingest_github_issues(
        self,
        repo: str,
        state: str = "all",
        per_page: int = 50,
        max_pages: int = 2,
        include_comments: bool = True,
    ) -> List[SourceMetadata]:
        """
        Fetch issues (and optionally comments) from a GitHub repo and return
        normalized SourceMetadata objects.

        This is intended to be deterministic and reproducible for a given repo
        and time window.
        """
        issues = list(
            self._iter_github_issues(
                repo=repo,
                state=state,
                per_page=per_page,
                max_pages=max_pages,
            )
        )
        sources: List[SourceMetadata] = []

        for issue in issues:
            issue_source = self._normalize_issue(repo, issue)
            sources.append(issue_source)

            if include_comments:
                for comment in self._iter_issue_comments(repo, issue["number"]):
                    comment_source = self._normalize_comment(repo, issue, comment)
                    sources.append(comment_source)

        return sources

    # --- GitHub REST helpers --------------------------------------------

    def _iter_github_issues(
        self,
        repo: str,
        state: str,
        per_page: int,
        max_pages: int,
    ) -> Iterable[Dict]:
        base_url = f"https://api.github.com/repos/{repo}/issues"
        params = {"state": state, "per_page": per_page}
        page = 1

        while page <= max_pages:
            params["page"] = page
            resp = self._session.get(base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            for item in data:
                # GitHub returns pull requests in the issues API; skip for now.
                if "pull_request" in item:
                    continue
                yield item
            page += 1

    def _iter_issue_comments(self, repo: str, issue_number: int) -> Iterable[Dict]:
        url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments"
        page = 1
        per_page = 50

        while True:
            params = {"page": page, "per_page": per_page}
            resp = self._session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            for comment in data:
                yield comment
            page += 1

    # --- Normalization ---------------------------------------------------

    def _normalize_issue(self, repo: str, issue: Dict) -> SourceMetadata:
        issue_id = f"{repo}#issue#{issue['number']}"
        internal_id = self._stable_id(issue_id)

        created_at = datetime.fromisoformat(issue["created_at"].replace("Z", "+00:00"))
        updated_at = (
            datetime.fromisoformat(issue["updated_at"].replace("Z", "+00:00"))
            if issue.get("updated_at")
            else None
        )

        body = issue.get("body") or ""
        title = issue.get("title") or ""

        return SourceMetadata(
            id=internal_id,
            source_type=SourceType.GITHUB_ISSUE,
            external_id=str(issue["number"]),
            repo=repo,
            url=HttpUrl(issue["html_url"]),
            author=issue["user"]["login"],
            created_at=created_at,
            updated_at=updated_at,
            title=title,
            body=body,
            raw=issue,
        )

    def _normalize_comment(
        self,
        repo: str,
        issue: Dict,
        comment: Dict,
    ) -> SourceMetadata:
        comment_id = f"{repo}#issue#{issue['number']}#comment#{comment['id']}"
        internal_id = self._stable_id(comment_id)

        created_at = datetime.fromisoformat(
            comment["created_at"].replace("Z", "+00:00")
        )
        updated_at = (
            datetime.fromisoformat(comment["updated_at"].replace("Z", "+00:00"))
            if comment.get("updated_at")
            else None
        )

        body = comment.get("body") or ""

        return SourceMetadata(
            id=internal_id,
            source_type=SourceType.GITHUB_COMMENT,
            external_id=str(comment["id"]),
            repo=repo,
            url=HttpUrl(comment["html_url"]),
            author=comment["user"]["login"],
            created_at=created_at,
            updated_at=updated_at,
            title=None,
            body=body,
            raw=comment,
        )

    @staticmethod
    def _stable_id(seed: str) -> str:
        """
        Deterministic internal id from a stable seed string.

        This makes re-ingestion idempotent as long as the seed stays stable.
        """
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


