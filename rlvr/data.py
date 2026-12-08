"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_OPERATORS = "+-*"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


# ---------------------------------------------------------------------------
# Kiểm tra kiểu dùng chung
# ---------------------------------------------------------------------------

def _is_int(value) -> bool:
    """int thật, không nhận bool (bool là lớp con của int trong Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


# ---------------------------------------------------------------------------
# Fingerprint biểu thức
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, str, int, int]]:
    """Tách expr thành token (loại, giá trị, vị trí đầu, vị trí cuối).

    Giữ vị trí để parser biết dấu trừ có nằm *liền* trước literal hay không.
    Chỉ nhận chữ số ASCII; ký tự lạ (dấu chấm, chữ, '_', '/'…) gây ValueError.
    """
    tokens = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in _DIGITS:
            start = i
            while i < len(expr) and expr[i] in _DIGITS:
                i += 1
            tokens.append(("num", expr[start:i], start, i))
        elif ch in _OPERATORS:
            tokens.append(("op", ch, i, i + 1))
            i += 1
        elif ch in "()":
            tokens.append((ch, ch, i, i + 1))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


class _Parser:
    """Recursive descent theo văn phạm:

        expr   := term (('+' | '-') term)*      # kết hợp trái
        term   := factor ('*' factor)*          # '*' ưu tiên hơn '+', '-'
        factor := NUMBER | '-' NUMBER (liền nhau) | '(' expr ')'

    Lá là int, nút nhị phân là tuple (op, trái, phải).
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc đột ngột.")
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        tree = self.expr()
        if self.peek() is not None:
            raise ValueError("Còn token thừa sau biểu thức.")
        return tree

    def expr(self):
        node = self.term()
        while (token := self.peek()) is not None and token[0] == "op" and token[1] in "+-":
            self.pos += 1
            node = (token[1], node, self.term())
        return node

    def term(self):
        node = self.factor()
        while (token := self.peek()) is not None and token[0] == "op" and token[1] == "*":
            self.pos += 1
            node = ("*", node, self.factor())
        return node

    def factor(self):
        token = self.take()
        kind, value, _, end = token
        if kind == "num":
            return int(value)
        if kind == "op" and value == "-":
            # Dấu âm một ngôi chỉ hợp lệ khi đứng liền trước literal: "-3" được,
            # "- 3", "-(3)", "--3" không được.
            nxt = self.peek()
            if nxt is None or nxt[0] != "num" or nxt[2] != end:
                raise ValueError("Dấu trừ một ngôi phải đứng liền trước số nguyên.")
            self.pos += 1
            return -int(nxt[1])
        if kind == "(":
            node = self.expr()
            closing = self.take()
            if closing[0] != ")":
                raise ValueError("Thiếu dấu ')'.")
            return node
        raise ValueError(f"Token không mong đợi: {value!r}")


def _canonical(tree) -> str:
    """Chuỗi chuẩn: lá -> str(int); nút -> "(trái op phải)", sắp con với + và *."""
    if isinstance(tree, int):
        return str(tree)  # chuẩn hóa qua giá trị: 007 -> 7, -0 -> 0
    op, left, right = tree
    left_s, right_s = _canonical(left), _canonical(right)
    if op in "+*":  # giao hoán: sắp từ điển; phép trừ giữ nguyên thứ tự
        left_s, right_s = sorted((left_s, right_s))
    return f"({left_s}{op}{right_s})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    try:
        return _canonical(_Parser(_tokenize(expr)).parse())
    except RecursionError as error:  # lồng ngoặc quá sâu
        raise ValueError("Biểu thức lồng quá sâu.") from error


# ---------------------------------------------------------------------------
# Chia split
# ---------------------------------------------------------------------------

def _canonical_json(row: dict) -> str:
    try:
        return json.dumps(row, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Dòng không chuyển được sang JSON.") from error


def _target_split(row: dict, heldout: set[str]) -> str:
    """Split đích: họ held-out luôn vào heldout, họ khác giữ split gốc."""
    if row["family"] in heldout:
        return "heldout"
    if row["split"] not in ("train_pool", "dev"):
        raise ValueError(f"Họ {row['family']} không thuộc held-out nên split phải là train_pool hoặc dev.")
    return row["split"]


def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(message, dict) for message in prompt):
        raise ValueError("prompt phải là list các message (dict).")
    if row.get("split") not in _SPLITS:
        raise ValueError("split phải thuộc train_pool, dev, heldout.")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là dãy tên họ, không phải một str.")
    try:
        heldout = set(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families phải là dãy tên họ.") from error
    if not all(_is_nonempty_str(family) for family in heldout):
        raise ValueError("Tên họ held-out phải là str khác rỗng.")

    # 1. Kiểm tra toàn bộ dữ liệu trước, tính sẵn các khóa cần dùng.
    prepared = []
    for row in rows:
        _validate_task_row(row)
        target = _target_split(row, heldout)
        fingerprint = expr_fingerprint(row["expr"])  # sai cú pháp -> ValueError
        try:
            digest = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError("prompt không băm được.") from error
        prepared.append((row["id"], _SPLIT_PRIORITY[target], _canonical_json(row), target, digest, fingerprint, row))

    # 2. Duyệt theo id tăng dần; cùng id: heldout > dev > train_pool, rồi JSON chuẩn.
    prepared.sort(key=lambda item: item[:3])

    # 3. Giữ bài đầu tiên, bỏ bài sau nếu trùng id, prompt hoặc fingerprint ở bất kỳ split nào.
    splits = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for task_id, _, _, target, digest, fingerprint, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        splits[target].append(copy.deepcopy(row))  # bản sao: không để caller sửa ngược rows
    return splits


# ---------------------------------------------------------------------------
# Calibration cho DAPO
# ---------------------------------------------------------------------------

def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0  # tránh sai số làm tròn kiểu 0.1 + 0.9**1
    p = float(p)
    return p ** G + (1.0 - p) ** G


def _index_passrates(passrates) -> dict[str, dict]:
    """Kiểm tra bảng pass rate và trả dict id -> dòng. Sai miền hoặc trùng ID gây ValueError."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng pass rate phải là dict.")
        if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8, kiểu int.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _index_passrates(passrates)

    # c = 4 trên 8 mẫu (p = 0,5) cho nhóm có phương sai reward lớn nhất nên đứng đầu.
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = {}
    for row in eligible:  # giữ thứ tự (abs(c-4), id) trong từng họ
        queues.setdefault(row["family"], []).append(row["id"])
    order = sorted(queues)
    cursor = {family: 0 for family in order}
    selected = []
    while len(selected) < n:
        for family in order:
            if len(selected) == n:
                break
            if cursor[family] < len(queues[family]):  # bỏ qua họ đã hết
                selected.append(queues[family][cursor[family]])
                cursor[family] += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _index_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, (list, tuple)) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list các str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu pass rate cho ID: {missing[:5]}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
