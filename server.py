"""
ClipVault — Backend Media Extractor API (FastAPI + yt-dlp)
-------------------------------------------------------
Provides a lightweight, CORS-enabled REST API that accepts a video URL
from the ClipVault frontend and returns direct downloadable MP4/MP3 stream metadata.

Quick Start:
    pip install fastapi uvicorn yt-dlp pydantic
    python server.py
"""

import os
import re
import uuid
import glob
import urllib.request
from typing import List, Optional
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
import yt_dlp


# Initialize FastAPI application
app = FastAPI(
    title="ClipVault Extractor API",
    description="Resolves public video URLs into downloadable MP4 and audio stream links.",
    version="2.4.0",
)

# Enable CORS so your Cloudflare Pages / Netlify / local index.html can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------

class ExtractRequest(BaseModel):
    """Incoming payload sent by the ClipVault frontend."""
    url: HttpUrl


class FormatOption(BaseModel):
    """Represents a single downloadable stream row in the ClipVault UI table."""
    quality: str
    format: str
    size: str
    downloadUrl: str
    formatId: Optional[str] = None


class ExtractResponse(BaseModel):
    """Structured metadata returned to the ClipVault frontend."""
    title: str
    platform: str
    duration: str
    thumbnail: str
    url: str
    formats: List[FormatOption]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def detect_platform_name(url_str: str) -> str:
    """Identifies a clean display name from the source hostname."""
    host = urlparse(url_str).netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        return "YouTube"
    if "tiktok.com" in host:
        return "TikTok"
    if "instagram.com" in host:
        return "Instagram"
    if "twitter.com" in host or "x.com" in host:
        return "X / Twitter"
    if "facebook.com" in host or "fb.watch" in host:
        return "Facebook"
    if "vimeo.com" in host:
        return "Vimeo"
    if "reddit.com" in host or "redd.it" in host:
        return "Reddit"
    return "Web Video"


def format_duration(seconds: Optional[float]) -> str:
    """Converts raw duration in seconds into MM:SS or HH:MM:SS format."""
    if not seconds or seconds <= 0:
        return "Live / Stream"
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_file_size(byte_count: Optional[int]) -> str:
    """Formats file size in bytes into a human-readable MB/GB label."""
    if not byte_count or byte_count <= 0:
        return "Stream"
    mb = byte_count / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


def build_clean_formats(info: dict) -> List[FormatOption]:
    """
    Filters raw yt-dlp formats into clean, user-friendly MP4 video tiers
    (1080p, 720p, SD) plus an isolated audio track for the ClipVault table.
    """
    raw_formats = info.get("formats", [])
    progressive_videos = {}
    adaptive_videos = {}
    fallback_video = None
    best_audio = None

    for fmt in raw_formats:
        stream_url = fmt.get("url")
        if not stream_url or not stream_url.startswith("http"):
            continue

        ext = (fmt.get("ext") or "mp4").lower()
        vcodec = fmt.get("vcodec") or "none"
        acodec = fmt.get("acodec") or "none"
        height = fmt.get("height") or 0
        size_bytes = fmt.get("filesize") or fmt.get("filesize_approx")

        # Skip manifest/playlist formats that browsers cannot save directly as a file
        protocol = (fmt.get("protocol") or "").lower()
        if "m3u8" in protocol or "dash" in protocol or ext in ("mhtml", "jpg", "png", "webp"):
            continue

        if vcodec != "none":
            has_audio = acodec != "none"
            tier = None
            label = None
            if height >= 1080:
                tier = "1080p"
                label = "1080p Full HD"
            elif height >= 720:
                tier = "720p"
                label = "720p HD"
            elif height > 0:
                tier = "sd"
                label = f"{height}p SD"

            target_map = progressive_videos if (ext == "mp4" and has_audio) else adaptive_videos
            if tier and tier not in target_map:
                target_map[tier] = FormatOption(
                    quality=label if has_audio else f"{label} (Video Only)",
                    format=ext.upper(),
                    size=format_file_size(size_bytes),
                    downloadUrl=stream_url,
                    formatId=fmt.get("format_id"),
                )

            if fallback_video is None and ext in ("mp4", "webm", "mov"):
                fallback_video = FormatOption(
                    quality=f"{height}p Video" if height else "Best Available Video",
                    format=ext.upper(),
                    size=format_file_size(size_bytes),
                    downloadUrl=stream_url,
                    formatId=fmt.get("format_id"),
                )

        # Collect highest bitrate audio-only stream
        if vcodec == "none" and acodec != "none":
            abr = fmt.get("abr") or 0
            if best_audio is None or abr > best_audio["abr"]:
                best_audio = {
                    "abr": abr,
                    "option": FormatOption(
                        quality=f"{int(abr) if abr else 320}kbps Audio Only",
                        format=ext.upper(),
                        size=format_file_size(size_bytes),
                        downloadUrl=stream_url,
                        formatId=fmt.get("format_id"),
                    ),
                }

    ordered_formats: List[FormatOption] = []
    for tier in ("1080p", "720p", "sd"):
        if tier in progressive_videos:
            ordered_formats.append(progressive_videos[tier])
        elif tier in adaptive_videos:
            ordered_formats.append(adaptive_videos[tier])

    if not ordered_formats and fallback_video:
        ordered_formats.append(fallback_video)

    if not ordered_formats and info.get("url"):
        ordered_formats.append(
            FormatOption(
                quality="Best Available HD",
                format=(info.get("ext") or "MP4").upper(),
                size=format_file_size(info.get("filesize") or info.get("filesize_approx")),
                downloadUrl=info["url"],
            )
        )

    if best_audio:
        ordered_formats.append(best_audio["option"])

    return ordered_formats


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root_status():
    """Health-check route so you can confirm the API is running in a browser."""
    return {
        "service": "ClipVault Extractor API",
        "status": "online",
        "extract_endpoint": "POST /extract",
    }


@app.post("/extract", response_model=ExtractResponse)
def extract_media(payload: ExtractRequest):
    """
    Accepts {"url": "..."} and extracts video metadata + direct stream links
    using yt-dlp without downloading the file onto your server's disk.
    """
    target_url = str(payload.url).strip()

    # Basic safety check against local/private network probing
    if re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.|10\.)", target_url):
        raise HTTPException(status_code=400, detail="Private or local URLs are not allowed.")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "extract_flat": False,
        "socket_timeout": 15,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios", "tv_embedded"]
            }
        },
        "http_headers": {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        },
    }

    # Optional: if YOUTUBE_COOKIES env var is set in Render, use it for bot-protected videos
    cookies_env = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if cookies_env:
        cookie_path = "/tmp/yt_cookies.txt"
        with open(cookie_path, "w", encoding="utf-8") as cf:
            cf.write(cookies_env)
        ydl_opts["cookiefile"] = cookie_path

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(target_url, download=False)

        if not info:
            raise HTTPException(status_code=404, detail="No downloadable media found at this URL.")

        formats = build_clean_formats(info)
        if not formats:
            raise HTTPException(
                status_code=422,
                detail="This video is private, DRM-protected, or has no public stream.",
            )

        return ExtractResponse(
            title=info.get("title") or "Extracted Media Stream",
            platform=detect_platform_name(target_url),
            duration=format_duration(info.get("duration")),
            thumbnail=info.get("thumbnail")
            or "https://placehold.co/640x360/111114/71717a?text=Media+Stream",
            url=target_url,
            formats=formats,
        )

    except HTTPException:
        raise
    except yt_dlp.utils.DownloadError as exc:
        err_msg = str(exc)
        if "Sign in to confirm you're not a bot" in err_msg:
            raise HTTPException(
                status_code=422,
                detail="YouTube blocked this cloud server IP. Add a YOUTUBE_COOKIES env var in Render or try TikTok/Vimeo/direct MP4 links.",
            )
        raise HTTPException(status_code=400, detail=f"Extraction failed: {err_msg[:180]}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Server error while resolving stream: {str(exc)[:160]}")




@app.get("/download")
def proxy_download(
    url: str = Query("", description="Direct media stream URL (fallback)"),
    source_url: str = Query("", description="Original webpage URL for yt-dlp"),
    format_id: str = Query("", description="yt-dlp format_id to download"),
    filename: str = Query("clipvault_media.mp4", description="Download filename"),
):
    """
    Downloads the requested stream via yt-dlp (preserving platform cookies and headers
    to prevent 403 Forbidden errors) and streams it to the browser as an attachment.
    """
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)[:100] or "clipvault_media.mp4"

    if source_url and source_url.startswith(("http://", "https://")):
        if re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.|10\.)", source_url):
            raise HTTPException(status_code=400, detail="Private or local URLs are not allowed.")

        job_id = uuid.uuid4().hex
        out_tmpl = f"/tmp/cv_{job_id}.%(ext)s"
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "outtmpl": out_tmpl,
            "socket_timeout": 20,
            "extractor_args": {
                "youtube": {"player_client": ["android", "ios", "tv_embedded"]}
            },
            "http_headers": {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            },
        }
        if format_id:
            ydl_opts["format"] = format_id

        cookies_env = os.environ.get("YOUTUBE_COOKIES", "").strip()
        if cookies_env:
            cookie_path = "/tmp/yt_cookies.txt"
            with open(cookie_path, "w", encoding="utf-8") as cf:
                cf.write(cookies_env)
            ydl_opts["cookiefile"] = cookie_path

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([source_url])
        except Exception as exc:
            for f in glob.glob(f"/tmp/cv_{job_id}.*"):
                try:
                    os.remove(f)
                except OSError:
                    pass
            raise HTTPException(status_code=502, detail=f"Download failed: {str(exc)[:140]}")

        matches = glob.glob(f"/tmp/cv_{job_id}.*")
        if not matches:
            raise HTTPException(status_code=500, detail="Downloaded file not found on server.")
        file_path = matches[0]
        file_size = os.path.getsize(file_path)

        def iter_file():
            try:
                with open(file_path, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        yield chunk
            finally:
                try:
                    os.remove(file_path)
                except OSError:
                    pass

        headers = {
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "Content-Length": str(file_size),
            "Access-Control-Allow-Origin": "*",
        }
        return StreamingResponse(iter_file(), media_type="application/octet-stream", headers=headers)

    # Fallback direct URL stream
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Invalid stream URL.")
    if re.search(r"(localhost|127\.0\.0\.1|0\.0\.0\.0|192\.168\.|10\.)", url):
        raise HTTPException(status_code=400, detail="Private or local URLs are not allowed.")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Referer": "https://www.tiktok.com/",
        },
    )
    try:
        upstream = urllib.request.urlopen(req, timeout=20)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream stream error: {str(exc)[:120]}")

    content_type = upstream.headers.get("Content-Type", "application/octet-stream")
    headers = {
        "Content-Disposition": f'attachment; filename="{safe_name}"',
        "Access-Control-Allow-Origin": "*",
    }
    content_length = upstream.headers.get("Content-Length")
    if content_length:
        headers["Content-Length"] = content_length

    def iter_chunks():
        try:
            while True:
                chunk = upstream.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            upstream.close()

    return StreamingResponse(iter_chunks(), media_type=content_type, headers=headers)


if __name__ == "__main__":
    # Uses the cloud host's PORT environment variable if present, otherwise 8000
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)