
"""
YouTube KZ-RU Code-Switching Research Dataset Pipeline

Pipeline:

1. Search channels
2. Select channels manually
3. Collect videos from channel upload playlists
4. Filter videos
5. Collect RAW comments
6. Clean + anonymize comments
7. Create research sample
8. Manual annotation

IMPORTANT:
- RAW files are never cleaned or modified.
- Code-switching is NOT automatically treated as ground truth.
- Heuristics are only used to prioritize comments for annotation.
- YouTube API key must be stored in an environment variable.

============================================================

STEP 1 — Find channels

        "қазақша подкаст" 
        "қазақша интервью" 
        "қазақша влог" 
        "қазақша шоу" 
        "Қазақстан подкаст" 
        "Қазақстан интервью" 
        "Қазақстан блогер" 
        "казахстанское интервью" 
        "казахстанский подкаст" 

============================================================

STEP 2 — Collect videos

============================================================

STEP 3 — Filter videos

This keeps:
- videos from the selected period
- videos longer than 2 minutes
- videos with at least one comment

============================================================

STEP 4 — Collect RAW comments

RAW comments contain the original text returned by YouTube API.

No spam removal.
No deduplication.
No language detection used for filtering.

============================================================

STEP 5 — Clean comments

Cleaning:
- remove very short/junk comments
- replace URLs with [URL]
- replace mentions with [MENTION]
- replace emails with [EMAIL]
- anonymize authors
- add auxiliary language/heuristic features

============================================================

STEP 6 — Create annotation sample


============================================================

FINAL DATASET STRUCTURE

Video-level:

video_id
video_url
video_title
channel_id
channel_name
channel_type
description
published_at
duration_sec
category_id
category_name
view_count
like_count
comment_count
subscriber_count
search_query
search_date
collected_at

Comment-level:

comment_id
video_id
comment_text
comment_published_at
like_count
reply_count
is_reply
parent_id
author_hash

Auxiliary:

langdetect_guess
heuristic_kz_cs_candidate

Manual annotation:

language_label
code_switch
switch_direction
dominant_language
num_switches
code_switch_density
annotation_confidence
annotation_notes
"""



import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# ============================================================
# OPTIONAL LANGUAGE DETECTION
# ============================================================

try:
    from langdetect import detect, DetectorFactory, LangDetectException

    DetectorFactory.seed = 0
    HAS_LANGDETECT = True

except ImportError:
    HAS_LANGDETECT = False


# ============================================================
# CONFIGURATION
# ============================================================

ANON_SALT = os.environ.get(
    "ANON_SALT",
    "CHANGE_THIS_SALT"
)

KZ_SPECIFIC_CHARS = "әғқңөұүһі"

DEFAULT_EXCLUDE_TITLE_KEYWORDS = [
    "реклама",
    "промокод",
    "sponsored",
    "#shorts",
]

SPAM_MARKERS = [
    "подпишись на меня",
    "взаимная подписка",
    "заработок в интернете",
    "переходи по ссылке",
    "выиграл приз",
    "казино",
]

URL_RE = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE
)

EMAIL_RE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"
)

MENTION_RE = re.compile(
    r"@[\w.]+"
)

REPEATED_CHAR_RE = re.compile(
    r"(.)\1{6,}"
)

EMOJI_ONLY_RE = re.compile(
    r"^[\s\U0001F300-\U0001FAFF"
    r"\U00002600-\U000027BF"
    r"\U0001F1E6-\U0001F1FF]+$"
)

ISO8601_DURATION_RE = re.compile(
    r"PT"
    r"(?:(?P<hours>\d+)H)?"
    r"(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+)S)?"
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def now_utc():
    return datetime.now(timezone.utc).isoformat()


def get_client(api_key=None):

    api_key = api_key or os.environ.get("YOUTUBE_API_KEY")

    if not api_key:
        sys.exit(
            "ERROR: YouTube API key not found.\n"
            "Set YOUTUBE_API_KEY or use --api-key."
        )

    return build(
        "youtube",
        "v3",
        developerKey=api_key,
        cache_discovery=False,
    )


def parse_duration(duration):

    match = ISO8601_DURATION_RE.match(duration or "")

    if not match:
        return 0

    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)

    return hours * 3600 + minutes * 60 + seconds


def save_jsonl(rows, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                )
                + "\n"
            )


def load_jsonl(path):

    rows = []

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()

            if line:
                rows.append(json.loads(line))

    return rows


def anonymize_author(channel_id, display_name):

    identifier = (
        channel_id
        or display_name
        or "unknown"
    ).strip()

    value = (
        ANON_SALT
        + identifier
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:16]


# ============================================================
# LANGUAGE / HEURISTICS
# ============================================================

def guess_language(text):

    if not HAS_LANGDETECT:
        return "unknown"

    if not text or len(text.strip()) < 3:
        return "unknown"

    try:
        return detect(text)

    except LangDetectException:
        return "unknown"


def has_cyrillic(text):

    return bool(
        re.search(
            r"[А-Яа-яЁё]",
            text
        )
    )


def has_latin(text):

    return bool(
        re.search(
            r"[A-Za-z]",
            text
        )
    )


def has_kazakh_specific_chars(text):

    text = text.lower()

    return any(
        char in text
        for char in KZ_SPECIFIC_CHARS
    )


def heuristic_cs_candidate(text):

    """
    This is NOT a code-switching label.

    It only identifies comments that may be useful
    for manual annotation.
    """

    if not text:
        return False

    kz_signal = has_kazakh_specific_chars(text)
    cyrillic = has_cyrillic(text)
    latin = has_latin(text)

    return (
        kz_signal
        and
        (cyrillic or latin)
    )


# ============================================================
# CLEANING
# ============================================================

def is_junk(text):

    if not text:
        return True

    text = text.strip()

    if len(text) < 2:
        return True

    if EMOJI_ONLY_RE.match(text):
        return True

    if REPEATED_CHAR_RE.search(text):

        compact = re.sub(
            r"\s+",
            "",
            text
        )

        if len(set(compact)) <= 4:
            return True

    lowered = text.lower()

    if any(
        marker in lowered
        for marker in SPAM_MARKERS
    ):
        return True

    return False


def clean_text(text):

    text = EMAIL_RE.sub(
        "[EMAIL]",
        text
    )

    text = URL_RE.sub(
        "[URL]",
        text
    )

    text = MENTION_RE.sub(
        "[MENTION]",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# STEP 1 — SEARCH CHANNELS
# ============================================================

def search_channels(args):

    youtube = get_client(args.api_key)

    found = {}

    search_date = now_utc()

    for query in args.queries:

        print(
            f"[SEARCH] {query}",
            file=sys.stderr
        )

        # Search channels
        try:

            response = (
                youtube.search()
                .list(
                    part="snippet",
                    q=query,
                    type="channel",
                    maxResults=min(
                        50,
                        args.max_per_query
                    ),
                    relevanceLanguage="ru",
                )
                .execute()
            )

            for item in response.get(
                "items",
                []
            ):

                snippet = item["snippet"]

                channel_id = snippet["channelId"]

                if channel_id not in found:

                    found[channel_id] = {
                        "channel_id": channel_id,
                        "channel_name": snippet.get(
                            "title",
                            ""
                        ),
                        "channel_url":
                            f"https://www.youtube.com/channel/{channel_id}",
                        "search_query": query,
                        "search_date": search_date,
                    }

        except HttpError as e:

            print(
                f"[ERROR] channel search failed: {e}",
                file=sys.stderr
            )

        # Search videos to discover additional channels
        try:

            response = (
                youtube.search()
                .list(
                    part="snippet",
                    q=query,
                    type="video",
                    maxResults=min(
                        50,
                        args.max_per_query
                    ),
                    relevanceLanguage="ru",
                )
                .execute()
            )

            for item in response.get(
                "items",
                []
            ):

                snippet = item["snippet"]

                channel_id = snippet["channelId"]

                if channel_id not in found:

                    found[channel_id] = {
                        "channel_id": channel_id,
                        "channel_name": snippet.get(
                            "channelTitle",
                            ""
                        ),
                        "channel_url":
                            f"https://www.youtube.com/channel/{channel_id}",
                        "search_query": query,
                        "search_date": search_date,
                    }

        except HttpError as e:

            print(
                f"[ERROR] video search failed: {e}",
                file=sys.stderr
            )

    # Get channel statistics
    channel_ids = list(found.keys())

    for start in range(
        0,
        len(channel_ids),
        50
    ):

        batch = channel_ids[
            start:start + 50
        ]

        try:

            response = (
                youtube.channels()
                .list(
                    part="snippet,statistics",
                    id=",".join(batch)
                )
                .execute()
            )

            for item in response.get(
                "items",
                []
            ):

                channel_id = item["id"]

                stats = item.get(
                    "statistics",
                    {}
                )

                found[channel_id].update({

                    "subscriber_count":
                        int(
                            stats.get(
                                "subscriberCount",
                                0
                            ) or 0
                        ),

                    "video_count":
                        int(
                            stats.get(
                                "videoCount",
                                0
                            ) or 0
                        ),

                    "channel_description":
                        item.get(
                            "snippet",
                            {}
                        ).get(
                            "description",
                            ""
                        )[:500],

                })

        except HttpError as e:

            print(
                f"[ERROR] channel statistics failed: {e}",
                file=sys.stderr
            )

    rows = list(found.values())

    save_jsonl(
        rows,
        args.out
    )

    print(
        f"[DONE] {len(rows)} unique channels -> {args.out}",
        file=sys.stderr
    )


# ============================================================
# CHANNEL FILE
# ============================================================

def load_channels(path):

    path = Path(path)

    if path.suffix.lower() == ".csv":

        with path.open(
            "r",
            encoding="utf-8"
        ) as f:

            return list(
                csv.DictReader(f)
            )

    return load_jsonl(path)


# ============================================================
# STEP 2 — VIDEOS
# ============================================================

def get_upload_playlist(
    youtube,
    channel_id
):

    response = (
        youtube.channels()
        .list(
            part="contentDetails",
            id=channel_id
        )
        .execute()
    )

    items = response.get(
        "items",
        []
    )

    if not items:
        return None

    return (
        items[0]
        ["contentDetails"]
        ["relatedPlaylists"]
        ["uploads"]
    )


def get_playlist_video_ids(
    youtube,
    playlist_id,
    max_videos
):

    video_ids = []

    page_token = None

    while len(video_ids) < max_videos:

        response = (
            youtube.playlistItems()
            .list(
                part="contentDetails",
                playlistId=playlist_id,
                maxResults=min(
                    50,
                    max_videos - len(video_ids)
                ),
                pageToken=page_token
            )
            .execute()
        )

        for item in response.get(
            "items",
            []
        ):

            video_ids.append(
                item[
                    "contentDetails"
                ]["videoId"]
            )

        page_token = response.get(
            "nextPageToken"
        )

        if not page_token:
            break

    return video_ids


def get_categories(youtube):

    response = (
        youtube.videoCategories()
        .list(
            part="snippet",
            regionCode="KZ"
        )
        .execute()
    )

    return {
        item["id"]:
            item["snippet"]["title"]
        for item in response.get(
            "items",
            []
        )
    }


def get_video_metadata(
    youtube,
    video_ids,
    category_names,
    channel_metadata
):

    rows = {}

    for start in range(
        0,
        len(video_ids),
        50
    ):

        batch = video_ids[
            start:start + 50
        ]

        response = (
            youtube.videos()
            .list(
                part=(
                    "snippet,"
                    "statistics,"
                    "contentDetails"
                ),
                id=",".join(batch)
            )
            .execute()
        )

        for item in response.get(
            "items",
            []
        ):

            snippet = item.get(
                "snippet",
                {}
            )

            stats = item.get(
                "statistics",
                {}
            )

            content = item.get(
                "contentDetails",
                {}
            )

            channel_id = snippet.get(
                "channelId",
                ""
            )

            channel = channel_metadata.get(
                channel_id,
                {}
            )

            video_id = item["id"]

            rows[video_id] = {

                "video_id":
                    video_id,

                "video_url":
                    f"https://www.youtube.com/watch?v={video_id}",

                "video_title":
                    snippet.get(
                        "title",
                        ""
                    ),

                "channel_id":
                    channel_id,

                "channel_name":
                    snippet.get(
                        "channelTitle",
                        ""
                    ),

                "channel_type":
                    channel.get(
                        "channel_type",
                        ""
                    ),

                "description":
                    snippet.get(
                        "description",
                        ""
                    )[:2000],

                "published_at":
                    snippet.get(
                        "publishedAt",
                        ""
                    ),

                "duration_sec":
                    parse_duration(
                        content.get(
                            "duration",
                            ""
                        )
                    ),

                "category_id":
                    snippet.get(
                        "categoryId",
                        ""
                    ),

                "category_name":
                    category_names.get(
                        snippet.get(
                            "categoryId",
                            ""
                        ),
                        "unknown"
                    ),

                "view_count":
                    int(
                        stats.get(
                            "viewCount",
                            0
                        ) or 0
                    ),

                "like_count":
                    int(
                        stats.get(
                            "likeCount",
                            0
                        ) or 0
                    ),

                "comment_count":
                    int(
                        stats.get(
                            "commentCount",
                            0
                        ) or 0
                    ),

                "subscriber_count":
                    channel.get(
                        "subscriber_count",
                        ""
                    ),

                "search_query":
                    channel.get(
                        "search_query",
                        ""
                    ),

                "search_date":
                    channel.get(
                        "search_date",
                        ""
                    ),

                "collected_at":
                    now_utc(),
            }

    return rows


def list_videos(args):

    youtube = get_client(args.api_key)

    channels = load_channels(
        args.channels_file
    )

    channel_metadata = {
        c["channel_id"]: c
        for c in channels
    }

    video_ids = []

    for channel in channels:

        channel_id = channel[
            "channel_id"
        ]

        print(
            f"[CHANNEL] "
            f"{channel.get('channel_name', channel_id)}",
            file=sys.stderr
        )

        playlist_id = get_upload_playlist(
            youtube,
            channel_id
        )

        if not playlist_id:

            print(
                "[SKIP] uploads playlist not found",
                file=sys.stderr
            )

            continue

        ids = get_playlist_video_ids(
            youtube,
            playlist_id,
            args.max_videos_per_channel
        )

        video_ids.extend(ids)

        print(
            f"  videos: {len(ids)}",
            file=sys.stderr
        )

    # Remove duplicate video IDs
    video_ids = list(
        dict.fromkeys(video_ids)
    )

    print(
        f"[INFO] unique videos: {len(video_ids)}",
        file=sys.stderr
    )

    categories = get_categories(
        youtube
    )

    videos = get_video_metadata(
        youtube,
        video_ids,
        categories,
        channel_metadata
    )

    rows = list(
        videos.values()
    )

    save_jsonl(
        rows,
        args.out
    )

    print(
        f"[DONE] {len(rows)} videos -> {args.out}",
        file=sys.stderr
    )


# ============================================================
# STEP 3 — FILTER VIDEOS
# ============================================================

def filter_videos(args):

    rows = load_jsonl(
        args.in_path
    )

    exclude_categories = set(
        args.exclude_categories
        or []
    )

    exclude_keywords = [
        x.lower()
        for x in (
            args.exclude_title_keywords
            or DEFAULT_EXCLUDE_TITLE_KEYWORDS
        )
    ]

    kept = []

    for row in rows:

        # Duration
        if (
            row["duration_sec"]
            < args.min_duration_sec
        ):
            continue

        # Categories
        if (
            row["category_id"]
            in exclude_categories
        ):
            continue

        # Comments
        if (
            row["comment_count"]
            < args.min_comment_count
        ):
            continue

        # Title keywords
        title = row[
            "video_title"
        ].lower()

        if any(
            keyword in title
            for keyword in exclude_keywords
        ):
            continue

        # Date
        published = row.get(
            "published_at",
            ""
        )

        if published:

            published_dt = datetime.fromisoformat(
                published.replace(
                    "Z",
                    "+00:00"
                )
            )

            if args.date_from:

                start = datetime.fromisoformat(
                    args.date_from
                ).replace(
                    tzinfo=published_dt.tzinfo
                )

                if published_dt < start:
                    continue

            if args.date_to:

                end = datetime.fromisoformat(
                    args.date_to
                ).replace(
                    tzinfo=published_dt.tzinfo
                )

                if published_dt > end:
                    continue

        kept.append(row)

    save_jsonl(
        kept,
        args.out
    )

    print(
        f"[DONE] {len(kept)} / {len(rows)} videos kept -> {args.out}",
        file=sys.stderr
    )


# ============================================================
# STEP 4 — RAW COMMENTS
# ============================================================

def comment_row(
    snippet,
    video_id,
    comment_id,
    parent_id,
    reply_count
):

    raw_text = (
        snippet.get(
            "textOriginal"
        )
        or snippet.get(
            "textDisplay"
        )
        or ""
    )

    author_channel_id = (
        snippet.get(
            "authorChannelId"
        )
        or {}
    ).get(
        "value",
        ""
    )

    return {

        # Unique YouTube comment ID
        "comment_id":
            comment_id,

        # Video relation
        "video_id":
            video_id,

        # IMPORTANT:
        # this is RAW text
        "comment_text_raw":
            raw_text,

        "comment_published_at":
            snippet.get(
                "publishedAt",
                ""
            ),

        "like_count":
            int(
                snippet.get(
                    "likeCount",
                    0
                ) or 0
            ),

        "reply_count":
            int(
                reply_count
                or 0
            ),

        "is_reply":
            bool(parent_id),

        "parent_id":
            parent_id,

        # Author is anonymized immediately.
        # We never save the original author name.
        "author_hash":
            anonymize_author(
                author_channel_id,
                snippet.get(
                    "authorDisplayName",
                    ""
                )
            ),

        "collected_at":
            now_utc(),
    }


def get_video_comments(
    youtube,
    video_id,
    max_comments
):

    rows = []

    page_token = None

    try:

        while len(rows) < max_comments:

            response = (
                youtube.commentThreads()
                .list(
                    part="snippet,replies",
                    videoId=video_id,
                    maxResults=min(
                        100,
                        max_comments - len(rows)
                    ),
                    pageToken=page_token,
                    textFormat="plainText"
                )
                .execute()
            )

            for thread in response.get(
                "items",
                []
            ):

                top_comment = (
                    thread[
                        "snippet"
                    ][
                        "topLevelComment"
                    ]
                )

                top_snippet = (
                    top_comment[
                        "snippet"
                    ]
                )

                top_id = (
                    top_comment["id"]
                )

                # Top-level comment
                rows.append(
                    comment_row(
                        top_snippet,
                        video_id,
                        top_id,
                        "",
                        thread[
                            "snippet"
                        ].get(
                            "totalReplyCount",
                            0
                        )
                    )
                )

                # Replies
                for reply in (
                    thread
                    .get(
                        "replies",
                        {}
                    )
                    .get(
                        "comments",
                        []
                    )
                ):

                    rows.append(
                        comment_row(
                            reply["snippet"],
                            video_id,
                            reply["id"],
                            top_id,
                            0
                        )
                    )

                    if len(rows) >= max_comments:
                        break

                if len(rows) >= max_comments:
                    break

            page_token = response.get(
                "nextPageToken"
            )

            if not page_token:
                break

    except HttpError as e:

        # Comments may be disabled
        if e.resp.status in (
            403,
            404
        ):

            print(
                f"[SKIP] comments unavailable: {video_id}",
                file=sys.stderr
            )

        else:
            raise

    return rows[:max_comments]


def get_comments(args):

    youtube = get_client(
        args.api_key
    )

    videos = load_jsonl(
        args.videos_file
    )

    all_comments = []

    for index, video in enumerate(
        videos,
        1
    ):

        video_id = video[
            "video_id"
        ]

        print(
            f"[{index}/{len(videos)}] "
            f"{video.get('video_title', '')[:60]}",
            file=sys.stderr
        )

        comments = get_video_comments(
            youtube,
            video_id,
            args.max_comments_per_video
        )

        # Add video-level metadata
        for comment in comments:

            comment.update({

                "video_url":
                    video.get(
                        "video_url",
                        ""
                    ),

                "video_title":
                    video.get(
                        "video_title",
                        ""
                    ),

                "channel_name":
                    video.get(
                        "channel_name",
                        ""
                    ),

                "channel_type":
                    video.get(
                        "channel_type",
                        ""
                    ),

                "description":
                    video.get(
                        "description",
                        ""
                    ),

                "video_published_at":
                    video.get(
                        "published_at",
                        ""
                    ),

                "duration_sec":
                    video.get(
                        "duration_sec",
                        ""
                    ),

                "category_name":
                    video.get(
                        "category_name",
                        ""
                    ),

                "view_count":
                    video.get(
                        "view_count",
                        ""
                    ),

                "video_like_count":
                    video.get(
                        "like_count",
                        ""
                    ),

                "video_comment_count":
                    video.get(
                        "comment_count",
                        ""
                    ),

                "subscriber_count":
                    video.get(
                        "subscriber_count",
                        ""
                    ),

                "search_query":
                    video.get(
                        "search_query",
                        ""
                    ),

                "search_date":
                    video.get(
                        "search_date",
                        ""
                    ),
            })

        all_comments.extend(
            comments
        )

        # Small delay
        time.sleep(
            args.delay
        )

    save_jsonl(
        all_comments,
        args.out
    )

    print(
        f"[DONE] RAW comments: "
        f"{len(all_comments)} -> {args.out}",
        file=sys.stderr
    )


# ============================================================
# STEP 5 — CLEAN COMMENTS
# ============================================================

def clean_comments(args):

    raw_rows = load_jsonl(
        args.in_path
    )

    cleaned = []

    seen_comment_ids = set()

    removed_junk = 0
    duplicate_ids = 0

    for row in raw_rows:

        comment_id = row[
            "comment_id"
        ]

        # Technical duplicate
        if comment_id in seen_comment_ids:

            duplicate_ids += 1
            continue

        seen_comment_ids.add(
            comment_id
        )

        raw_text = row.get(
            "comment_text_raw",
            ""
        )

        # Remove junk ONLY here.
        if is_junk(raw_text):

            removed_junk += 1
            continue

        text = clean_text(
            raw_text
        )

        if not text:
            removed_junk += 1
            continue

        row["comment_text"] = text

        # Auxiliary features
        row["langdetect_guess"] = (
            guess_language(text)
        )

        row["heuristic_kz_cs_candidate"] = (
            heuristic_cs_candidate(text)
        )

        # Manual annotation fields
        row["language_label"] = ""
        row["code_switch"] = ""
        row["switch_direction"] = ""
        row["dominant_language"] = ""
        row["num_switches"] = ""
        row["code_switch_density"] = ""
        row["annotation_confidence"] = ""
        row["annotation_notes"] = ""

        # We no longer need the raw field
        # in the annotation file.
        # The original RAW dataset remains untouched.
        row.pop(
            "comment_text_raw",
            None
        )

        cleaned.append(
            row
        )

    save_jsonl(
        cleaned,
        args.out
    )

    print(
        f"[DONE] cleaned: {len(cleaned)}",
        file=sys.stderr
    )

    print(
        f"[INFO] junk removed: {removed_junk}",
        file=sys.stderr
    )

    print(
        f"[INFO] duplicate IDs removed: {duplicate_ids}",
        file=sys.stderr
    )


# ============================================================
# STEP 6 — SAMPLING
# ============================================================

def sample_comments(args):

    rows = load_jsonl(
        args.in_path
    )

    random.seed(
        args.seed
    )

    # Group by video
    by_video = {}

    for row in rows:

        video_id = row[
            "video_id"
        ]

        by_video.setdefault(
            video_id,
            []
        ).append(row)

    videos = list(
        by_video.keys()
    )

    random.shuffle(
        videos
    )

    sample = []

    # Round-robin sampling across videos
    # to avoid taking almost everything from
    # only a few highly commented videos.

    position = 0

    while (
        len(sample)
        < args.n
        and videos
    ):

        video_id = videos[
            position % len(videos)
        ]

        comments = by_video[
            video_id
        ]

        if comments:

            comment = comments.pop(
                random.randrange(
                    len(comments)
                )
            )

            sample.append(
                comment
            )

        # Remove exhausted videos
        if not comments:

            videos.remove(
                video_id
            )

        if videos:
            position += 1

    # Final shuffle
    random.shuffle(
        sample
    )

    save_jsonl(
        sample,
        args.out
    )

    cs_candidates = sum(
        bool(
            r.get(
                "heuristic_kz_cs_candidate",
                False
            )
        )
        for r in sample
    )

    print(
        f"[DONE] annotation sample: "
        f"{len(sample)} -> {args.out}",
        file=sys.stderr
    )

    print(
        f"[INFO] heuristic CS candidates: "
        f"{cs_candidates} "
        f"({cs_candidates / len(sample) * 100:.1f}%)"
        if sample
        else "[INFO] no comments sampled",
        file=sys.stderr
    )

# ============================================================
# STEP 2B — AUTOMATIC RESEARCH VIDEO SAMPLING
# ============================================================

def channel_is_obviously_unsuitable(channel):
    """
    Remove clearly unsuitable channels for this research.

    This is a sampling filter, not a judgement about
    the quality of the channel.
    """

    name = (
        channel.get("channel_name", "")
        or ""
    ).lower()

    description = (
        channel.get("channel_description", "")
        or ""
    ).lower()

    text = name + " " + description

    exclude_keywords = [

        # Politics / government
        "народная партия",
        "партия",
        "политик",
        "политика",
        "депутат",
        "сенат",
        "мажилис",
        "выборы",
        "президент",
        "министр",
        "министерство",
        "парламент",
        "правительство",
        "курултай",
        "әкім",
        "әкімдік",
        "мәжіліс",
        "саясат",
        "саяси",
        "сайлау",

        # News / media
        "новости",
        "news",
        "жаңалық",
        "телеканал",
        "журналистика",

        # Gaming
        "minecraft",
        "gaming",
        "gameplay",
        "гейминг",
        "игры",
        "ойын",

        # Kids
        "мультик",
        "мультфильм",
        "kids",
        "детский",
        "детские",
        "nursery",
        "baby",

        # Music
        "music",
        "музыка",
        "lyrics",
        "караоке",
        "remix",
        "cover",
        "әнші",

        # Other unsuitable formats
        "asmr",
        "релакс",
        "relax",
    ]

    if any(
        keyword in text
        for keyword in exclude_keywords
    ):
        return True

    subscribers = int(
        channel.get(
            "subscriber_count",
            0
        ) or 0
    )

    videos = int(
        channel.get(
            "video_count",
            0
        ) or 0
    )

    if subscribers < 500:
        return True

    if videos < 10:
        return True

    return False


def detect_channel_type(channel):

    name = (
        channel.get("channel_name", "")
        or ""
    ).lower()

    description = (
        channel.get("channel_description", "")
        or ""
    ).lower()

    text = name + " " + description

    # Stand-up / comedy
    standup_keywords = [
        "стендап",
        "stand up",
        "stand-up",
        "standup",
        "комедия",
        "юмор",
        "комик",
        "әзіл",
        "әзілкеш",
    ]

    if any(
        keyword in text
        for keyword in standup_keywords
    ):
        return "standup_comedy"

    # Podcast / interview
    podcast_keywords = [
        "podcast",
        "подкаст",
        "интервью",
        "interview",
        "сұхбат",
        "әңгіме",
        "разговор",
        "talk",
    ]

    if any(
        keyword in text
        for keyword in podcast_keywords
    ):
        return "podcast_interview"

    # Entertainment
    entertainment_keywords = [
        "show",
        "шоу",
        "comedy",
        "юмор",
        "развлекатель",
        "entertainment",
        "көңіл",
    ]

    if any(
        keyword in text
        for keyword in entertainment_keywords
    ):
        return "entertainment"

    # Vlog / lifestyle
    vlog_keywords = [
        "vlog",
        "влог",
        "блог",
        "lifestyle",
        "travel",
        "күнделікті",
    ]

    if any(
        keyword in text
        for keyword in vlog_keywords
    ):
        return "vlog"

    return "general"


def score_channel(channel):

    """
    Simple suitability signal for creating a diverse
    research sampling pool.

    This is NOT a quality ranking.
    """

    name = (
        channel.get("channel_name", "")
        or ""
    ).lower()

    description = (
        channel.get("channel_description", "")
        or ""
    ).lower()

    text = name + " " + description

    score = 0

    positive_keywords = [
        "подкаст",
        "podcast",
        "интервью",
        "interview",
        "сұхбат",
        "әңгіме",
        "разговор",
        "vlog",
        "влог",
        "блог",
        "шоу",
        "стендап",
        "stand up",
        "комедия",
        "юмор",
        "қазақ",
        "казахстан",
        "қазақстан",
    ]

    for keyword in positive_keywords:

        if keyword in text:
            score += 2

    subscribers = int(
        channel.get(
            "subscriber_count",
            0
        ) or 0
    )

    videos = int(
        channel.get(
            "video_count",
            0
        ) or 0
    )

    if subscribers >= 5000:
        score += 2

    if subscribers >= 50000:
        score += 2

    if videos >= 50:
        score += 1

    return score


def auto_select_channels(
    channels,
    target_channels,
    seed
):

    random.seed(seed)

    candidates = []

    for channel in channels:

        if channel_is_obviously_unsuitable(
            channel
        ):
            continue

        channel_type = detect_channel_type(
            channel
        )

        channel["_auto_type"] = channel_type

        channel["_research_score"] = (
            score_channel(channel)
        )

        candidates.append(channel)

    # Sort by score first
    candidates.sort(
        key=lambda x: x["_research_score"],
        reverse=True
    )

    # ---------------------------------------------------------
    # Desired channel diversity
    # ---------------------------------------------------------

    quotas = {
        "podcast_interview": 5,
        "standup_comedy": 3,
        "entertainment": 3,
        "vlog": 3,
        "general": 1,
    }

    selected = []

    for channel_type, quota in quotas.items():

        pool = [
            c
            for c in candidates
            if c["_auto_type"] == channel_type
        ]

        random.shuffle(pool)

        for channel in pool[:quota]:

            if len(selected) >= target_channels:
                break

            selected.append(channel)

    # ---------------------------------------------------------
    # Fill remaining places
    # ---------------------------------------------------------

    if len(selected) < target_channels:

        selected_ids = {
            c["channel_id"]
            for c in selected
        }

        remaining = [
            c
            for c in candidates
            if c["channel_id"]
            not in selected_ids
        ]

        random.shuffle(remaining)

        for channel in remaining:

            selected.append(channel)

            if len(selected) >= target_channels:
                break

    return selected


def classify_research_category(
    title,
    channel_type
):

    title_lower = (
        title or ""
    ).lower()

    # ---------------------------------------------------------
    # Stand-up / comedy
    # ---------------------------------------------------------

    standup_keywords = [
        "стендап",
        "stand up",
        "stand-up",
        "standup",
        "юмор",
        "комедия",
        "комик",
        "шутк",
        "әзіл",
        "әзілкеш",
    ]

    if any(
        keyword in title_lower
        for keyword in standup_keywords
    ):
        return "standup_comedy"

    # ---------------------------------------------------------
    # Vlog / lifestyle
    # ---------------------------------------------------------

    vlog_keywords = [
        "vlog",
        "влог",
        "мой день",
        "день из жизни",
        "обычный день",
        "24 часа",
        "путешеств",
        "travel",
        "поездк",
        "европа",
        "астана",
        "алматы",
    ]

    if any(
        keyword in title_lower
        for keyword in vlog_keywords
    ):
        return "vlog_lifestyle"

    # ---------------------------------------------------------
    # Podcast / interview
    # ---------------------------------------------------------

    podcast_keywords = [
        "подкаст",
        "podcast",
        "интервью",
        "гость",
        "разговор",
        "история",
        "вопросы",
        "ответы",
    ]

    if any(
        keyword in title_lower
        for keyword in podcast_keywords
    ):
        return "podcast_interview"

    # ---------------------------------------------------------
    # Entertainment
    # ---------------------------------------------------------

    entertainment_keywords = [
        "шоу",
        "show",
        "reality",
        "реалити",
        "челлендж",
        "challenge",
        "игра",
        "соревнован",
        "battle",
        "vs",
    ]

    if any(
        keyword in title_lower
        for keyword in entertainment_keywords
    ):
        return "entertainment"

    # ---------------------------------------------------------
    # Expert / educational
    # ---------------------------------------------------------

    expert_keywords = [
        "психолог",
        "врач",
        "доктор",
        "дерматолог",
        "эксперт",
        "советы",
        "как правильно",
        "образование",
        "здоровье",
        "наука",
        "career",
        "учеб",
    ]

    if any(
        keyword in title_lower
        for keyword in expert_keywords
    ):
        return "expert_educational"

    # If the channel itself has a useful type,
    # use that as a fallback.

    if channel_type == "standup_comedy":
        return "standup_comedy"

    if channel_type == "vlog":
        return "vlog_lifestyle"

    if channel_type == "entertainment":
        return "entertainment"

    if channel_type == "podcast_interview":
        return "podcast_interview"

    return "other"


def video_is_suitable(
    video,
    min_duration_sec,
    min_comment_count
):

    title = (
        video.get("video_title", "")
        or ""
    )

    title_lower = title.lower()

    duration = int(
        video.get(
            "duration_sec",
            0
        ) or 0
    )

    comments = int(
        video.get(
            "comment_count",
            0
        ) or 0
    )

    # Basic requirements
    if duration < min_duration_sec:
        return False

    if comments < min_comment_count:
        return False

    # Shorts
    if "#shorts" in title_lower:
        return False

    if "shorts" in title_lower:
        return False

    # ---------------------------------------------------------
    # Political / government
    # ---------------------------------------------------------

    political_keywords = [
        "выборы",
        "президент",
        "министр",
        "министерство",
        "депутат",
        "сенат",
        "мажилис",
        "парламент",
        "правительство",
        "политика",
        "политик",
        "курултай",
        "чиновник",
        "власть",
        "назначение",
        "санкции",
        "война",
        "беженц",

        "сайлау",
        "министрлік",
        "мәжіліс",
        "үкімет",
        "саясат",
        "саяси",
        "құрылтай",
        "әкім",
        "әкімдік",
        "соғыс",
        "босқын",
    ]

    if any(
        keyword in title_lower
        for keyword in political_keywords
    ):
        return False

    # ---------------------------------------------------------
    # News
    # ---------------------------------------------------------

    news_keywords = [
        "новости",
        "news",
        "новост",
        "главные события",
        "последние события",
        "срочно",
        "breaking",
        "произошло",
        "заявил",
        "заявила",
        "сообщил",
        "сообщила",
        "официально",
    ]

    if any(
        keyword in title_lower
        for keyword in news_keywords
    ):
        return False

    # ---------------------------------------------------------
    # Explicit / sexual
    # ---------------------------------------------------------

    explicit_keywords = [
        "в*бкам",
        "вебкам",
        "секс",
        "порно",
        "porn",
        "интим",
        "голая",
        "голый",
        "постель",
        "төсек",
        "жыныстық",
        "эротик",
    ]

    if any(
        keyword in title_lower
        for keyword in explicit_keywords
    ):
        return False

    # ---------------------------------------------------------
    # Gambling
    # ---------------------------------------------------------

    gambling_keywords = [
        "казино",
        "ставки",
        "ставка",
        "букмекер",
        "1xbet",
        "pin-up",
        "pinup",
        "азарт",
    ]

    if any(
        keyword in title_lower
        for keyword in gambling_keywords
    ):
        return False

    # ---------------------------------------------------------
    # Music
    # ---------------------------------------------------------

    music_keywords = [
        "official music video",
        "music video",
        "official video",
        "клип",
        "караоке",
        "минус",
    ]

    if any(
        keyword in title_lower
        for keyword in music_keywords
    ):
        return False

    # ---------------------------------------------------------
    # Obvious advertising
    # ---------------------------------------------------------

    promo_keywords = [
        "реклама",
        "промокод",
        "sponsored",
        "promo",
        "промо",
        "скидка",
        "купить",
        "заказать",
        "менеджер",
        "марафон",
        "интенсив",
    ]

    if any(
        keyword in title_lower
        for keyword in promo_keywords
    ):
        return False

    return True


def auto_sample_videos(args):

    random.seed(args.seed)

    # ---------------------------------------------------------
    # Load channels
    # ---------------------------------------------------------

    channels = load_jsonl(
        args.channels_file
    )

    print(
        f"[INFO] channels loaded: {len(channels)}"
    )

    # ---------------------------------------------------------
    # Select channels
    # ---------------------------------------------------------

    selected_channels = auto_select_channels(
        channels,
        target_channels=args.channels,
        seed=args.seed
    )

    print(
        f"[INFO] selected channels: "
        f"{len(selected_channels)}"
    )

    # Remove internal helper fields
    # before saving.
    clean_selected_channels = []

    for channel in selected_channels:

        channel = dict(channel)

        channel.pop(
            "_auto_type",
            None
        )

        channel.pop(
            "_research_score",
            None
        )

        clean_selected_channels.append(
            channel
        )

    save_jsonl(
        clean_selected_channels,
        args.channels_out
    )

    # ---------------------------------------------------------
    # YouTube API
    # ---------------------------------------------------------

    youtube = get_client(
        args.api_key
    )

    categories = get_categories(
        youtube
    )

    all_selected_videos = []

    # ---------------------------------------------------------
    # Process channels
    # ---------------------------------------------------------

    for channel in selected_channels:

        channel_id = channel.get(
            "channel_id",
            ""
        )

        channel_name = channel.get(
            "channel_name",
            ""
        )

        channel_type = detect_channel_type(
            channel
        )

        print(
            f"[CHANNEL] "
            f"{channel_name} -> {channel_type}"
        )

        # -----------------------------------------------------
        # Upload playlist
        # -----------------------------------------------------

        upload_playlist_id = get_upload_playlist(
            youtube,
            channel_id
        )

        if not upload_playlist_id:

            print(
                "  [SKIP] upload playlist not found"
            )

            continue

        # -----------------------------------------------------
        # Video IDs
        # -----------------------------------------------------

        video_ids = get_playlist_video_ids(
            youtube,
            upload_playlist_id,
            args.max_video_pool
        )

        if not video_ids:

            print(
                "  [SKIP] no videos found"
            )

            continue

        # -----------------------------------------------------
        # Video metadata
        # -----------------------------------------------------

        channel_metadata = {
            channel_id: channel
        }

        videos_dict = get_video_metadata(
            youtube,
            video_ids,
            categories,
            channel_metadata
        )

        videos = list(
            videos_dict.values()
        )

        # -----------------------------------------------------
        # Filter
        # -----------------------------------------------------

        eligible = []

        for video in videos:

            if not video_is_suitable(
                video,
                args.min_duration_sec,
                args.min_comment_count
            ):
                continue

            research_category = (
                classify_research_category(
                    video.get(
                        "video_title",
                        ""
                    ),
                    channel_type
                )
            )

            video[
                "research_category"
            ] = research_category

            eligible.append(video)

        print(
            f"  eligible videos: "
            f"{len(eligible)}"
        )

        if not eligible:

            print(
                "  selected videos: 0"
            )

            continue

        # -----------------------------------------------------
        # Prefer category diversity inside channel
        # -----------------------------------------------------

        grouped = {}

        for video in eligible:

            category = video.get(
                "research_category",
                "other"
            )

            grouped.setdefault(
                category,
                []
            ).append(video)

        for group in grouped.values():
            random.shuffle(group)

        selected = []

        # First: one video from each category
        categories_available = list(
            grouped.keys()
        )

        random.shuffle(
            categories_available
        )

        for category in categories_available:

            if len(selected) >= args.videos_per_channel:
                break

            if grouped[category]:

                selected.append(
                    grouped[category].pop()
                )

        # Then fill remaining slots
        remaining = []

        for group in grouped.values():
            remaining.extend(group)

        random.shuffle(
            remaining
        )

        while (
            len(selected)
            < args.videos_per_channel
            and remaining
        ):

            selected.append(
                remaining.pop()
            )

        print(
            f"  selected videos: "
            f"{len(selected)}"
        )

        for video in selected:

            video["channel_type"] = (
                channel_type
            )

            video["channel_name"] = (
                channel_name
            )

            video["channel_id"] = (
                channel_id
            )

            all_selected_videos.append(
                video
            )

    # ---------------------------------------------------------
    # Final shuffle
    # ---------------------------------------------------------

    random.shuffle(
        all_selected_videos
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    save_jsonl(
        all_selected_videos,
        args.out
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    category_counts = {}

    for video in all_selected_videos:

        category = video.get(
            "research_category",
            "other"
        )

        category_counts[category] = (
            category_counts.get(
                category,
                0
            ) + 1
        )

    print(
        f"[DONE] sampled videos: "
        f"{len(all_selected_videos)} -> "
        f"{args.out}"
    )

    print(
        "[INFO] research categories:"
    )

    for category, count in sorted(
        category_counts.items()
    ):

        print(
            f"  {category}: {count}"
        )

    print(
        f"[DONE] selected channels -> "
        f"{args.channels_out}"
    )

# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "YouTube KZ-RU Code-Switching "
            "Research Dataset Pipeline"
        )
    )

    parser.add_argument(
        "--api-key",
        default=None
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # --------------------------------------------------------
    # search-channels
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "search-channels"
    )

    p.add_argument(
        "--queries",
        nargs="+",
        required=True
    )

    p.add_argument(
        "--max-per-query",
        type=int,
        default=20
    )

    p.add_argument(
        "--out",
        default="channels_found.jsonl"
    )

    p.set_defaults(
        func=search_channels
    )

    # --------------------------------------------------------
    # list-videos
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "list-videos"
    )

    p.add_argument(
        "--channels-file",
        required=True
    )

    p.add_argument(
        "--max-videos-per-channel",
        type=int,
        default=300
    )

    p.add_argument(
        "--out",
        default="videos_raw.jsonl"
    )

    p.set_defaults(
        func=list_videos
    )
    
    # --------------------------------------------------------
    # auto-sample-videos
    # --------------------------------------------------------

    p = subparsers.add_parser("auto-sample-videos")

    p.add_argument(
        "--channels-file",
        required=True
    )

    p.add_argument(
        "--channels",
        type=int,
        default=15
    )

    p.add_argument(
        "--videos-per-channel",
        type=int,
        default=3
    )

    p.add_argument(
        "--max-video-pool",
        type=int,
        default=150
    )

    p.add_argument(
        "--min-duration-sec",
        type=int,
        default=120
    )

    p.add_argument(
        "--min-comment-count",
        type=int,
        default=20
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42
    )

    p.add_argument(
        "--channels-out",
        default="channels_auto_selected.jsonl"
    )

    p.add_argument(
        "--out",
        default="videos_sampled.jsonl"
    )

    p.set_defaults(func=auto_sample_videos)

    # --------------------------------------------------------
    # filter-videos
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "filter-videos"
    )

    p.add_argument(
        "--in",
        dest="in_path",
        required=True
    )

    p.add_argument(
        "--out",
        default="videos_filtered.jsonl"
    )

    p.add_argument(
        "--date-from",
        default=None
    )

    p.add_argument(
        "--date-to",
        default=None
    )

    p.add_argument(
        "--min-duration-sec",
        type=int,
        default=120
    )

    p.add_argument(
        "--exclude-categories",
        nargs="*",
        default=["10"]
    )

    p.add_argument(
        "--min-comment-count",
        type=int,
        default=1
    )

    p.add_argument(
        "--exclude-title-keywords",
        nargs="*",
        default=None
    )

    p.set_defaults(
        func=filter_videos
    )

    # --------------------------------------------------------
    # get-comments
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "get-comments"
    )

    p.add_argument(
        "--videos-file",
        required=True
    )

    p.add_argument(
        "--max-comments-per-video",
        type=int,
        default=300
    )

    p.add_argument(
        "--delay",
        type=float,
        default=0.05
    )

    p.add_argument(
        "--out",
        default="comments_raw.jsonl"
    )

    p.set_defaults(
        func=get_comments
    )

    # --------------------------------------------------------
    # clean-comments
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "clean-comments"
    )

    p.add_argument(
        "--in",
        dest="in_path",
        required=True
    )

    p.add_argument(
        "--out",
        default="comments_cleaned.jsonl"
    )

    p.set_defaults(
        func=clean_comments
    )

    # --------------------------------------------------------
    # sample
    # --------------------------------------------------------

    p = subparsers.add_parser(
        "sample"
    )

    p.add_argument(
        "--in",
        dest="in_path",
        required=True
    )

    p.add_argument(
        "--n",
        type=int,
        default=3000
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42
    )

    p.add_argument(
        "--out",
        default="comments_for_annotation.jsonl"
    )

    p.set_defaults(
        func=sample_comments
    )

    args = parser.parse_args()

    args.func(args)


if __name__ == "__main__":
    main()
