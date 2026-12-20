"""Seasonal shelves: titles for a time of year, ranked for each viewer like a
tag's titles (api.shelf_titles). The app offers the winter shelf from
December to February, as a strip under the tabs (app/src/shelf.tsx)."""
from __future__ import annotations

from typing import NamedTuple


class Shelf(NamedTuple):
    tags: tuple[str, ...]       # AniList tags, at rank >= TAG_RANK_MIN
    picks: tuple[int, ...]      # hand-picked titles the tags miss
    skip: tuple[int, ...]       # titles a tag brings in that do not belong
    min_mean: float             # nothing MAL rates lower


# Titles where Christmas or winter carries the story but neither tag does;
# picked by hand and checked against the catalogue on 2026-12-20. Tokyo
# Godfathers, Kanon (2006), Spy x Family: Code: White, The Disappearance of
# Haruhi Suzumiya, Wolf Children, Yuri!!! on Ice and Medalist come in
# through the tags.
WINTER_PICKS = (
    4224,    # Toradora!: its Christmas arc
    18245,   # White Album 2: one winter, Christmas included
    8676,    # Amagami SS: the run-up to Christmas Eve
    2924,    # ef: A Tale of Memories.: Christmas
    52198,   # Kaguya-sama wa Kokurasetai: First Kiss wa Owaranai: Christmas
    1689,    # Byousoku 5 Centimeter: the train through the snow
    34798,   # Yuru Camp△: camping in winter
    38474,   # Yuru Camp△ Season 2
    35838,   # Shoujo Shuumatsu Ryokou: a journey through snow (Snowscape below the cut)
)

# Titles the tags bring in where winter is a backdrop at most, a promo, or a
# sequel from the middle of a long series; gone through on 2026-12-20, all 88
# titles of the shelf then. The ones below WINTER_MIN_MEAN need no entry.
WINTER_SKIP = (
    52771,   # Honkai Impact 3rd: Concept Animation (a game's promo)
    36432,   # Toaru Majutsu no Index III
    52995,   # Arifureta Season 3
    31706,   # Fate/kaleid liner Prisma Illya 3rei!!
    61851,   # Isekai Quartet 3
    28013,   # Macross Delta
    1400,    # Macross 7 Movie
    39167,   # Girls & Panzer das Finale Part 4
    38959,   # Lord El-Melloi II: Rail Zeppelin Grace Note
    60732,   # Mizu Zokusei no Mahoutsukai
    2950,    # Doubutsu no Mori Movie
    10257,   # Pretty Rhythm: Aurora Dream (Ice Sports: idols on a skating stage)
    17249,   # Pretty Rhythm: Rainbow Live
    12863,   # Pretty Rhythm: Dear My Future
    22215,   # Pretty Rhythm: All Star Selection
    21707,   # Pretty Rhythm Movie: All Star Selection
    34032,   # King of Prism: Pride the Hero
    61952,   # Luo Xiaohei Zhanji 2
    42106,   # Jiang Ziya
    3847,    # Sekai Meisaku Douwa: Hakuchou no Ouji
    8108,    # Tottoko Hamtarou Movie 3
    144,     # Kanon (2002): the 2006 remake stays
)
WINTER_MIN_MEAN = 6.5

SHELVES: dict[str, Shelf] = {
    "winter": Shelf(tags=("Snowscape", "Ice Sports"), picks=WINTER_PICKS,
                    skip=WINTER_SKIP, min_mean=WINTER_MIN_MEAN),
}
