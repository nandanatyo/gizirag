from gizirag.anonymization import IdentifierMasker
from gizirag.data import load_corpus, normalize_name
from gizirag.gold import IDENTICAL, KEY_MISSING, TEXT_DIFFERS, assign_gold
from gizirag.preprocessing import Preprocessor, load_stopwords


def test_question_preprocessing_matches_subbab_4_4_1():
    assert Preprocessor()("Apa tujuan diet pada pasien ini?") == [
        "tujuan",
        "diet",
        "pasien",
    ]


def test_numbers_punctuation_and_single_letters_are_dropped():
    assert Preprocessor()("BB 12,5 kg; TB/U: P50 (a)") == ["bb", "kg", "tb"]


def test_stopwords_keep_domain_terms():
    stopwords = load_stopwords()
    assert {"apa", "yang", "pada", "ini"} <= stopwords
    assert not {"tujuan", "syarat", "prinsip", "tinggi", "rendah"} & stopwords


def test_document_names_are_normalized():
    assert normalize_name("  Laporan  A.chunks.json") == normalize_name("laporan a.pdf")


def test_corpus_uses_pdf_name_and_page_level_keys(chunk_dir):
    corpus = load_corpus(chunk_dir)
    assert len(corpus) == 4
    assert set(corpus.by_doc) == {"laporan a", "laporan b panjang"}
    # chunk_index restarts per page, so (page, index) is needed to identify a chunk
    assert corpus.by_key[("laporan a", 5, 0)] != corpus.by_key[("laporan a", 6, 0)]


def test_gold_assignment_statuses(small_corpus):
    from gizirag.data import QAItem

    def item(qid, page, index, context):
        return QAItem(qid, "laporan a", page, index, "q", "a", context, "tujuan_diet")

    gold = assign_gold(
        [
            item(
                1,
                5,
                0,
                "Tujuan diet:  memberikan makanan sesuai kebutuhan gizi pasien.",
            ),
            item(2, 5, 1, "Prinsip diet tinggi protein."),
            item(3, 9, 0, "tidak ada"),
        ],
        small_corpus,
    )
    assert gold[1].status == IDENTICAL and gold[1].chunk_id == 0
    assert gold[2].status == TEXT_DIFFERS and 0.5 < gold[2].similarity < 1
    assert gold[3].status == KEY_MISSING and gold[3].chunk_id is None


def test_hospital_names_are_masked_generically():
    masker = IdentifierMasker()
    text, n = masker.mask("Pasien dirujuk dari RSUD Kota Contoh ke rumah sakit lain.")
    assert text == "Pasien dirujuk dari <RS> ke rumah sakit lain."
    assert n == 1
    text, _ = masker.mask("Dirawat di Rumah Sakit Umum Daerah dr. Contoh Sehat sejak kemarin.")
    assert text == "Dirawat di <RS> sejak kemarin."


def test_common_words_after_bare_rs_are_kept():
    masker = IdentifierMasker()
    for sentence in (
        "Pasien dirawat di RS. Edukasi gizi diberikan kepada keluarga.",
        "Selama di RS Hal ini berkaitan dengan asupan.",
        "RS Intake Protein Kebutuhan Target",
        "RS HARI KE-1 makan siang",
    ):
        assert masker.mask(sentence) == (sentence, 0)


def test_name_words_outside_the_stop_list_are_still_masked():
    masker = IdentifierMasker()
    assert masker.mask("Kontrol di RS Keluarga Contoh.")[0] == "Kontrol di <RS>."


def test_military_title_case_and_upper_case_hospital_forms_are_masked():
    masker = IdentifierMasker()
    assert masker.mask("di ruang R5 RSPAL Dr. Contoh")[0] == "di ruang R5 <RS>"
    assert masker.mask("Dirawat Di Rsup Dr. Contoh Kota.")[0] == "Dirawat Di <RS>."
    assert masker.mask("DI RUMAH SAKIT PARU DR. CONTOH SEHAT")[0] == "DI <RS>"


def test_local_identifier_list_is_applied():
    masker = IdentifierMasker(["Klinik Sentosa"])
    assert masker.mask("kontrol di klinik sentosa.")[0] == "kontrol di <RS>."


def test_local_identifier_list_replaces_longest_name_first():
    masker = IdentifierMasker(["Klinik Contoh", "Klinik Contoh Sehat"])
    assert masker.mask("rujukan dari Klinik Contoh Sehat.")[0] == "rujukan dari <RS>."


def test_person_identifiers_after_labels_are_masked():
    masker = IdentifierMasker()
    cases = {
        "DPJP : dr. Budi Contoh, Sp.A\nRuang : Anak": "DPJP : <NAMA>, Sp.A\nRuang : Anak",
        "DPJB : dr. Budi.\nDiagnosa": "DPJB : <NAMA>\nDiagnosa",
        "NAMA MAHASISWA: SITI CONTOH\nNIM: 240170200111999": "NAMA MAHASISWA: <NAMA>\nNIM: <NIM>",
        "Nama Penyuluh : Ani Contoh, Budi Contoh\nTujuan": "Nama Penyuluh : <NAMA>\nTujuan",
        "Disusun Oleh:\nSiti Contoh\n210070100111999\nPROGRAM": (
            "Disusun Oleh:\n<NAMA>\n<NIM>\nPROGRAM"
        ),
        "Nama : M. Budi Contoh No RM : <NO_REG>": "Nama : <NAMA> No RM : <NO_REG>",
        "Pemateri | Ani Contoh\nPeserta | Keluarga": "Pemateri | <NAMA>\nPeserta | Keluarga",
        "Siti Contoh - 240170200111999 / Mata Kuliah": "<NAMA> - <NIM> / Mata Kuliah",
        "SITI CONTOH\n240170200111999": "<NAMA>\n<NIM>",
        "Clinical Instructor\nAni Contoh Sari, S.Gz, M.Sc\nNIK. 1234567890123456": (
            "Clinical Instructor\n<NAMA>, S.Gz, M.Sc\nNIK. <NO_ID>"
        ),
        "NIP. 19700101 199001 1 001": "NIP. <NO_ID>",
        "Pemateri Ani Contoh Sari\nPeserta": "Pemateri <NAMA>\nPeserta",
        "DOSEN PEMBIMBING\nANI CONTOH SARI\n": "DOSEN PEMBIMBING\n<NAMA>\n",
        "CLINICAL INSTRUCTOR DOSEN PEMBIMBING\nANI CONTOH SARI\n": (
            "CLINICAL INSTRUCTOR DOSEN PEMBIMBING\n<NAMA>\n"
        ),
        "Ahli Gizi | Ani Contoh Sari,\nS. Gz | Tanda tangan": (
            "Ahli Gizi | <NAMA>,\nS. Gz | Tanda tangan"
        ),
        "Ani Contoh A, Sst. Gz": "<NAMA>, Sst. Gz",
    }
    for raw, expected in cases.items():
        assert masker.mask(raw)[0] == expected


def test_initials_placeholders_and_ordinary_sentences_are_kept():
    masker = IdentifierMasker()
    for text in (
        "Nama : An. K | Umur : 4 tahun",
        "Nama : <NAMA>\nJenis Kelamin : Perempuan",
        "Oleh karena itu, diet diberikan bertahap.",
        "Koordinasi dengan DPJP dan apoteker terkait obat.",
        "Skrining STAMP dan media DBMP untuk pasien GERD.",
        "Monitoring RR, SpO2, gejala. Kemudian, MP-ASI dimulai.",
        "Pola Makan Mahasiswa Yang Mengkonsumsi Mi Instan.\nKTI.",
    ):
        assert masker.mask(text) == (text, 0)
