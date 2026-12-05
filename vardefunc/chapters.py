import os
from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple, Self, overload, override

from pyparsebluray import mpls
from pyparsebluray.mpls.playlist_mark import PlaylistMark

__all__ = ["MPLS_TICKS_PER_SECOND", "ChapterEntry", "ChapterList"]

MPLS_TICKS_PER_SECOND = 45000


class ChapterEntry(NamedTuple):
    """A single chapter entry: start time (rebased to episode start) and display name."""

    start: timedelta
    name: str


class ChapterList(Sequence[ChapterEntry]):
    """An ordered list of chapter entries, serializable to OGM/XML chapter files."""

    def __init__(self, chapters: Iterator[ChapterEntry] | None = None) -> None:
        self._chapters = list(chapters) if chapters is not None else []

    @overload
    def __getitem__(self, index: int, /) -> ChapterEntry: ...
    @overload
    def __getitem__(self, index: slice, /) -> list[ChapterEntry]: ...
    @override
    def __getitem__(self, index: int | slice) -> ChapterEntry | list[ChapterEntry]:
        return self._chapters[index]

    @override
    def __iter__(self) -> Iterator[ChapterEntry]:
        yield from self._chapters

    @override
    def __len__(self) -> int:
        return len(self._chapters)

    def to_ogm(self) -> str:
        """Serialize as OGM chapter file content (CHAPTERnn=HH:MM:SS.mmm / CHAPTERnnNAME=...)."""
        lines = []
        for i, chapter in enumerate(self, start=1):
            total_ms = round(chapter.start.total_seconds() * 1000)
            hours, rem = divmod(total_ms, 3_600_000)
            minutes, rem = divmod(rem, 60_000)
            seconds, ms = divmod(rem, 1000)
            lines.append(f"CHAPTER{i:02d}={hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}")
            lines.append(f"CHAPTER{i:02d}NAME={chapter.name}")
        return "\n".join(lines) + ("\n" if lines else "")

    def save_ogm(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(self.to_ogm(), encoding="utf-8")

    @classmethod
    def from_marks(cls, marks: Sequence[PlaylistMark], intime: int) -> Self:
        """Build from BDMV PlayListMarks (45 kHz ticks), rebased so the episode starts at 0."""
        if not marks:
            return cls()

        offset = min(intime, marks[0].mark_timestamp)

        return cls(
            ChapterEntry(
                start=timedelta(seconds=(m.mark_timestamp - offset) / MPLS_TICKS_PER_SECOND),
                name=f"Chapter {n:02.0f}",
            )
            for n, m in enumerate(sorted(marks, key=lambda m: m.mark_timestamp), start=1)
        )

    @classmethod
    def from_m2ts(cls, src: str | os.PathLike[str]) -> Self:
        """
        Parse the chapters of a single episode (m2ts clip) from the BDMV playlist marks.

        Finds the .mpls whose PlayItem references ``src`` (matched by clip filename and codec identifier)
        and returns the PlayListMarks linked to that PlayItem, rebased so the episode starts at 0.

        :param src:     Path to the .m2ts file of the episode

        :return:        ChapterList of the episode
        """
        src = Path(src).resolve()

        if src.suffix.lower() != ".m2ts":
            raise ValueError(f"Expected an .m2ts file, got '{src.name}'")

        if (stream_dir := src.parent).name.lower() != "stream":
            raise ValueError(f"'{src}' is not in a BDMV STREAM folder")

        if not (playlist_dir := stream_dir.parent / "PLAYLIST").is_dir():
            raise FileNotFoundError(f"PLAYLIST folder not found next to '{stream_dir}'")

        codec = src.suffix.lower().lstrip(".")
        for mpls_path in sorted(playlist_dir.rglob("*.mpls")):
            data = mpls.load_mpls(mpls_path)

            for i, playitem in enumerate(data.playlist.play_items):
                if playitem.clip_information_filename == src.stem and playitem.clip_codec_identifier.lower() == codec:
                    marks = [m for m in data.playlist_marks.playlist_marks if m.ref_to_play_item_id == i]
                    return cls.from_marks(marks, playitem.intime)

        raise ValueError(f"No playlist in '{playlist_dir}' references clip '{src.stem}.{codec}'")
