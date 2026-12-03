"""Masking of residual identifiers before any text leaves the machine.

The provided corpus is already anonymized for patient names, dates, registration numbers and
locations. Two kinds of identifiers remain and are masked here:

* health facilities (hospitals, primary care centres, clinics), replaced by ``<RS>`` through
  generic patterns plus a local list of names the patterns miss (one per line, in a file that
  is excluded from version control);
* people that appear next to a fixed label: the attending doctor ("DPJP : dr. ..."), the
  student author ("Nama Mahasiswa : ...", "Disusun Oleh:"), a patient name written in full
  ("Nama : ..."), replaced by ``<NAMA>``, and student numbers, replaced by ``<NIM>``. The
  label itself is kept, so the structure of the text stays readable.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

# A hospital prefix (or the long form "Rumah Sakit ...") followed by optional abbreviations
# with a period ("Dr.", "DR.", "dr.", "Prof.", "M.") and one to three capitalized words.
# A line break is allowed after the prefix and after an abbreviation because PDF
# extraction often wraps the name onto the next line; further words must stay on the
# same line. Common sentence words and nutrition terms such as "Pasien", "Hasil" or
# "Asupan" end the match, so text after the name stays intact. The second group lists words
# that were found right after a bare "RS" at the start of a sentence or a table cell; without
# it they would be removed as if they were hospital names. Words that can also begin a real
# hospital name (for example "Anak", "Ibu", "Harapan", "Keluarga") are deliberately left out.
# Prefixes include military and national hospitals (RSPAL, RSPAD, RSUPN, RST, Rumkital) and the
# title-case spellings that appear in reference lists ("Rsup", "Rspi", "Rs").
_PREFIX = (
    r"\b(?:RSUPN|RSPAL|RSPAD|RSAL|RSAU|RSPI|RSUD|RSUP|RSIA|RSAB|RST|RSJ|RSI|RSU|RS|"
    r"Rsud|Rsup|Rspi|Rsu|Rs|Rumkital|Rumkit)\b\.?"
)
_LONG_FORM = (
    r"\b(?:Rumah|RUMAH)[ \t]+(?:Sakit|SAKIT)"
    r"(?:[ \t]+(?:Umum|UMUM|Daerah|DAERAH|Ibu[ \t]+dan[ \t]+Anak|IBU[ \t]+DAN[ \t]+ANAK|"
    r"Islam|ISLAM|Paru|PARU))*"
)
_STOP = (  # case-insensitive, so upper-case titles such as "GIZI PADA PASIEN" also stop
    r"(?!(?i:Pasien|Penatalaksanaan|Hasil|Data|Berdasarkan|Tabel|Gambar|Gizi|Makanan|Tahun|Jurnal|Saat|"
    r"Diet|Nama|Zat|Pada|Dan|Yang|Dengan|Untuk|Dari|Sejak|Selama|Setelah|Sesuai|"
    r"Menurut|Tanggal|Ruang|Bagian|Instalasi|Pemeriksaan|Status|Riwayat|Asupan|Energi|"
    r"Protein|Lemak|Karbohidrat|Kebutuhan|Berat|Intervensi|Monitoring|Evaluasi|"
    r"Skrining|Diagnosa|Diagnosis|"
    r"Intake|Hal|Metode|Pemantauan|Ketika|Edukasi|Target|Sebagai|Dilakukan|Oleh|Nasi|"
    r"Perhitungan|Kalium|Susu|Hipoksia|Pengurangan|Bentuk|Baru|Sedangkan|Terkait|Pemberian|"
    r"Panjang|Biokimia|Monev|Kelas|Hari|HARI)\b)"
)
_ABBREVIATIONS = r"(?:(?:[A-Z][A-Za-z]{0,3}|dr)\.\s*|dr\s+)*"
_WORD = _STOP + r"[A-Z][\w'’\-]*"
_NAME = r"(?:\s+|(?<=\.))" + _ABBREVIATIONS + _WORD + r"(?:[ \t]+" + _WORD + r"){0,2}"

DEFAULT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(_PREFIX + _NAME),
    re.compile(_LONG_FORM + _NAME),
)

PERSON_PLACEHOLDER = "<NAMA>"
STUDENT_ID_PLACEHOLDER = "<NIM>"
STAFF_ID_PLACEHOLDER = "<NO_ID>"

# Person identifiers. Each pattern keeps the named group "label" and replaces the rest.
# The order matters: numbers are masked first, so that "<NIM>" can anchor the name before it.
_TITLES = r"(?:(?:dr|Dr|DR|drg|Prof|PROF)\.?[ \t]*)*"
_CAPITALISED_WORDS = r"[A-Z][A-Za-z'’.]*(?:[ \t]+[A-Z][A-Za-z'’.]*){0,5}"
_FULL_NAME = r"[A-Z][A-Za-z'’.]*(?:[ \t]+[A-Z][A-Za-z'’.]*){1,5}"  # two or more words
_END_OF_LINE = r"(?=[ \t]*(?:\n|\||$))"
_ROLE = (
    r"(?:nama[ \t]+)?(?:intern|mahasiswa|penyuluh|praktikan|penulis|pemateri|pembicara|"
    r"narasumber|fasilitator|clinical[ \t]+instructor|preseptor|preceptor|"
    r"(?:dosen[ \t]+)?pembimbing)"
)
# Roles that are always followed by a person, used when there is no ":" or "|" separator.
# "mahasiswa", "penulis" and "intern" are left out because they also start ordinary titles.
_STANDALONE_ROLE = (
    r"(?:nama[ \t]+(?:intern|mahasiswa|penulis)|penyuluh|praktikan|pemateri|pembicara|"
    r"narasumber|fasilitator|clinical[ \t]+instructor|preseptor|preceptor|"
    r"(?:dosen[ \t]+)?pembimbing)"
)
# Academic and professional degrees written after a name ("Ani Contoh, S.Gz, M.Sc").
_DEGREE = (
    r"(?:S\.?[ \t]?(?:Gz|GZ)|SST|Sst|S\.?[ \t]?ST|S\.?[ \t]?Tr\.?[ \t]?Gz|A\.?[ \t]?Md|"
    r"M\.?[ \t]?Kes|M\.?[ \t]?Gizi|M\.?[ \t]?Gz|M\.?[ \t]?Sc|M\.P\.?|MP\b(?!-)|RDN?\b|"
    r"Sp\.?[ \t]?[A-Z]{1,4}\b|S\.?[ \t]?Kep|PhD)"  # "SpO2" and "MP-ASI" are not degrees
)
PERSON_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Student number after a label, then any bare 15-digit number (the student number format).
    (
        re.compile(r"(?P<label>\b(?i:NIM)\b[ \t]*[:.]?[ \t]*)\d[\d \t.]{5,20}\d"),
        STUDENT_ID_PLACEHOLDER,
    ),
    (re.compile(r"(?P<label>)\b\d{15}\b"), STUDENT_ID_PLACEHOLDER),
    # Staff and national identity numbers (NIK, NIP), then any bare 16-digit number.
    (
        re.compile(
            r"(?P<label>\b(?:NIK|NIP)\b[ \t]*[:.]?[ \t]*)\d[\d./\-]*(?:[ \t]\d[\d./\-]*)*"
            r"(?:/[A-Z]+\b)?"
        ),
        STAFF_ID_PLACEHOLDER,
    ),
    (re.compile(r"(?P<label>)\b\d{16}\b"), STAFF_ID_PLACEHOLDER),
    # A name right before a student number, on the same line ("Name - <NIM>") or the line above.
    (
        re.compile(r"(?m)(?P<label>^[ \t]*)" + _FULL_NAME + r"(?=[ \t]*[-–][ \t]*<NIM>)"),
        PERSON_PLACEHOLDER,
    ),
    (
        re.compile(r"(?m)(?P<label>^[ \t]*)" + _FULL_NAME + r"(?=[ \t]*\n[ \t]*<NIM>)"),
        PERSON_PLACEHOLDER,
    ),
    # Attending doctor: name up to the first comma (specialist title) or the end of the line.
    (
        re.compile(r"(?P<label>\b(?i:DPJ[PB])[ \t]*:[ \t]*)" + _TITLES + r"[A-Z][^\n,|]{0,60}?"
                   r"(?=[ \t]*(?:,|\n|\||$))"),
        PERSON_PLACEHOLDER,
    ),
    # Student, educator or author name after a role label (":" or a table cell "|").
    (
        re.compile(
            r"(?P<label>\b(?i:" + _ROLE + r")[ \t]*[:|][ \t]*)[A-Za-z][^\n|]*?" + _END_OF_LINE
        ),
        PERSON_PLACEHOLDER,
    ),
    # A role label followed only by a space or a line break, then a full name on its own.
    (
        re.compile(
            r"(?P<label>\b(?i:" + _STANDALONE_ROLE + r")(?:[ \t]+|[ \t]*[:|]?[ \t]*\n[ \t]*))"
            + r"(?!(?i:" + _ROLE + r")\b)" + _FULL_NAME + _END_OF_LINE
        ),
        PERSON_PLACEHOLDER,
    ),
    # A name followed by a degree, as in signature blocks; the degree itself is kept.
    (
        re.compile(
            r"(?P<label>)(?<![\w.'’])(?!" + _DEGREE + r"|(?:Gz|GZ)\b)" + _CAPITALISED_WORDS
            # The comma is required ("STAMP" or "GERD" stay); the degree may wrap to the next line.
            + r"(?=,[ \t]*\n?[ \t]*" + _DEGREE + r")"
        ),
        PERSON_PLACEHOLDER,
    ),
    # Cover page "Oleh:" / "Disusun Oleh:" followed by a line of capitalised words.
    (
        re.compile(r"(?P<label>\b(?i:(?:disusun[ \t]+)?oleh)[ \t]*:[ \t]*\n?[ \t]*)"
                   + _CAPITALISED_WORDS + _END_OF_LINE),
        PERSON_PLACEHOLDER,
    ),
    # A patient name written in full (two or more words); initials such as "An. K" stay.
    (
        re.compile(r"(?P<label>\b(?i:nama(?:[ \t]+pasien)?)[ \t]*:[ \t]*)"
                   r"(?:[A-Z]\.[ \t]*)?[A-Z][a-z'’]{2,}(?:[ \t]+[A-Z][a-z'’]{2,})+"),
        PERSON_PLACEHOLDER,
    ),
)


def load_identifier_list(path: str | Path | None) -> list[str]:
    """Read extra identifiers (one per line, '#' for comments) if the file exists."""
    if path is None or not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


class IdentifierMasker:
    def __init__(self, extra_identifiers: list[str] | None = None, placeholder: str = "<RS>"):
        self.placeholder = placeholder
        # Longest names first, so "Klinik Contoh Sehat" is replaced before "Klinik Contoh".
        listed = sorted(extra_identifiers or [], key=len, reverse=True)
        self.patterns = [
            re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE) for name in listed
        ] + list(DEFAULT_PATTERNS)

    def _mask_organisations(self, text: str) -> tuple[str, int]:
        total = 0
        for pattern in self.patterns:
            text, n = pattern.subn(self.placeholder, text)
            total += n
        return text, total

    @staticmethod
    def _mask_persons(text: str) -> tuple[str, int]:
        total = 0
        for pattern, placeholder in PERSON_PATTERNS:
            text, n = pattern.subn(lambda m, ph=placeholder: m.group("label") + ph, text)
            total += n
        return text, total

    def mask(self, text: str) -> tuple[str, int]:
        """Return the masked text and the number of replacements."""
        text, n_org = self._mask_organisations(text)
        text, n_person = self._mask_persons(text)
        return text, n_org + n_person

    def mask_all(self, texts: list[str]) -> tuple[list[str], Counter]:
        report: Counter = Counter()
        out = []
        for text in texts:
            masked, n_org = self._mask_organisations(text)
            masked, n_person = self._mask_persons(masked)
            out.append(masked)
            report["replacements"] += n_org + n_person
            report["facility_replacements"] += n_org
            report["person_replacements"] += n_person
            report["chunks_changed"] += int(n_org + n_person > 0)
        return out, report
