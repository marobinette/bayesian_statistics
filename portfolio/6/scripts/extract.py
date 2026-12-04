"""
Extract per-move rows (clock, eval, blunder flag) from a Lichess monthly PGN dump.

Streams the PGN line by line and stops once --max-games qualifying games are
collected, so the full (200+ GB) file is never read. A game qualifies if:
  - Event is a rated blitz game
  - TimeControl matches --time-control (default 180+0, so clocks are comparable)
  - Termination is "Normal" or "Time forfeit" (drops abandoned games)
  - Both ratings are present
  - The movetext contains engine evals (%eval), i.e. the game was analyzed

Output: one row per move (observational unit = a move).

Usage:
  python extract.py --pgn /path/to/lichess_db_standard_rated_2021-03.pgn \
                    --out ../data/moves.csv --max-games 5000
"""

import argparse
import csv
import math
import re
import sys
import time

# One move token: "12. Nf3?! { [%eval 0.31] [%clk 0:02:41] }" or "12... e5 { ... }"
MOVE_RE = re.compile(r"(\d+)(\.|\.\.\.)\s+([^\s{?!]+)([?!]*)\s+\{([^}]*)\}")
EVAL_RE = re.compile(r"\[%eval\s+([^\]\s]+)\]")
CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+)\]")
HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')

# Our blunder definition: drop in mover's win probability >= 0.15 on the [0, 1]
# scale (= 0.30 on Lichess's [-1, 1] "winning chances" scale, the current Lichess
# rule). The inline "??" marks in older dumps used a different rule, so we keep
# both and use blunder_wp in the analysis.
BLUNDER_WP = 0.15

MATE_CP = 1000  # mates and large evals are clipped to +/- 10 pawns
KEEP_TERMINATIONS = {"Normal", "Time forfeit"}

FIELDS = [
    "game_id", "player", "color", "rating", "opp_rating", "opp_gap",
    "ply", "move_no", "clock_before_s", "clock_after_s", "time_spent_s",
    "eval_before", "eval_after", "mate_before", "win_before", "win_after",
    "win_drop", "blunder_wp", "judgment", "blunder", "mistake", "inaccuracy",
    "berserk", "tournament", "result", "termination", "eco", "opening",
]


def parse_eval(tok):
    """Return (centipawns from White's perspective, is_mate). Clipped to +/-MATE_CP."""
    if tok.startswith("#"):
        n = int(tok[1:])
        return (MATE_CP if n > 0 else -MATE_CP), True
    cp = round(float(tok) * 100)
    return max(-MATE_CP, min(MATE_CP, cp)), False


def win_prob(cp):
    """Lichess winning-chances curve, mapped to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def process_game(headers, movetext, writer):
    """Write per-move rows for one game. Returns number of rows written."""
    game_id = headers.get("Site", "").rsplit("/", 1)[-1]
    white, black = headers["White"], headers["Black"]
    w_elo, b_elo = int(headers["WhiteElo"]), int(headers["BlackElo"])
    base = int(headers["TimeControl"].split("+")[0])
    result = headers.get("Result", "*")
    term = headers.get("Termination", "")

    # Clock before each side's next move. Start from each side's first recorded
    # %clk rather than the base time: in arena tournaments a player may
    # "berserk", halving their starting clock (180 -> 90 s). Lichess does not
    # run the clock on each side's first move, so first %clk = starting clock.
    clock = {"white": None, "black": None}
    berserk = {"white": 0, "black": 0}
    prev_cp, prev_mate = None, False         # eval (White persp.) before the current move
    n = 0

    for ply, m in enumerate(MOVE_RE.finditer(movetext), start=1):
        move_no, dots, _san, annot, comment = m.groups()
        color = "white" if dots == "." else "black"
        sign = 1 if color == "white" else -1

        clk = CLK_RE.search(comment)
        ev = EVAL_RE.search(comment)
        clock_after = int(clk.group(1)) * 3600 + int(clk.group(2)) * 60 + int(clk.group(3)) if clk else None
        cp_after, mate_after = parse_eval(ev.group(1)) if ev else (None, False)

        if clock[color] is None:
            clock[color] = clock_after if clock_after is not None else base
            berserk[color] = int(clock[color] <= base / 2)
        clock_before = clock[color]
        player, rating, opp_rating = (white, w_elo, b_elo) if color == "white" else (black, b_elo, w_elo)

        # Evals from the mover's perspective, in pawns
        eb = sign * prev_cp / 100 if prev_cp is not None else None
        ea = sign * cp_after / 100 if cp_after is not None else None
        wb = win_prob(sign * prev_cp) if prev_cp is not None else None
        wa = win_prob(sign * cp_after) if cp_after is not None else None

        if color == "white":
            res = {"1-0": 1, "0-1": 0}.get(result, 0.5)
        else:
            res = {"1-0": 0, "0-1": 1}.get(result, 0.5)

        writer.writerow({
            "game_id": game_id,
            "eco": headers.get("ECO", "?"),
            "opening": headers.get("Opening", "?"),
            "player": player,
            "color": color,
            "rating": rating,
            "opp_rating": opp_rating,
            "opp_gap": opp_rating - rating,
            "ply": ply,
            "move_no": int(move_no),
            "clock_before_s": clock_before,
            "clock_after_s": clock_after,
            "time_spent_s": (clock_before - clock_after) if (clock_before is not None and clock_after is not None) else None,
            "eval_before": eb,
            "eval_after": ea,
            "mate_before": int(prev_mate),
            "win_before": round(wb, 4) if wb is not None else None,
            "win_after": round(wa, 4) if wa is not None else None,
            "win_drop": round(wb - wa, 4) if (wb is not None and wa is not None) else None,
            "blunder_wp": int(wb - wa >= BLUNDER_WP) if (wb is not None and wa is not None) else None,
            "judgment": annot,
            "blunder": int(annot == "??"),
            "mistake": int(annot == "?"),
            "inaccuracy": int(annot == "?!"),
            "berserk": berserk[color],
            "tournament": int("tournament" in headers.get("Event", "")),
            "result": res,
            "termination": term,
        })
        n += 1

        if clock_after is not None:
            clock[color] = clock_after
        prev_cp, prev_mate = (cp_after, mate_after) if ev else (None, False)

    return n


def qualifies(h, time_control):
    return (
        h.get("Event", "").startswith("Rated Blitz")
        and h.get("TimeControl") == time_control
        and h.get("Termination") in KEEP_TERMINATIONS
        and h.get("WhiteElo", "?").isdigit()
        and h.get("BlackElo", "?").isdigit()
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True, help="Path to Lichess monthly PGN (uncompressed)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--max-games", type=int, default=5000, help="Stop after this many qualifying games")
    ap.add_argument("--time-control", default="180+0", help='TimeControl header to keep, e.g. "180+0"')
    args = ap.parse_args()

    t0 = time.time()
    seen = kept = rows = 0
    headers = {}

    with open(args.pgn, "r", encoding="utf-8", errors="replace") as f, \
         open(args.out, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()

        for line in f:
            if line.startswith("["):
                hm = HEADER_RE.match(line)
                if hm:
                    headers[hm.group(1)] = hm.group(2)
                continue
            if not line.strip():
                continue

            # Movetext line: end of a game
            seen += 1
            if qualifies(headers, args.time_control) and "%eval" in line:
                rows += process_game(headers, line, writer)
                kept += 1
                if kept % 500 == 0:
                    print(f"kept {kept:,} / scanned {seen:,} games, {rows:,} moves, "
                          f"{time.time() - t0:.0f}s", file=sys.stderr)
                if kept >= args.max_games:
                    break
            headers = {}

    print(f"Done: kept {kept:,} of {seen:,} scanned games -> {rows:,} moves "
          f"in {time.time() - t0:.0f}s. Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
