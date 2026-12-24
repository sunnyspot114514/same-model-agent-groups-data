from scripts.aamas2027_setup.answer_format_audit_v3 import explicit_answer


def test_complete_explicit_forms_and_whitespace():
    labels, options = ['A','B'], ['first option', '4.69']
    assert explicit_answer('Answer: B', 'end_turn', labels, options) == ('B','explicit_answer_marker')
    assert explicit_answer('B. 4.69', 'end_turn', labels, options) == ('B','letter_and_exact_option')
    assert explicit_answer('A. first  option', 'end_turn', labels, options)[0] == 'A'


def test_conflict_unsupported_label_and_truncation_remain_missing():
    labels, options = ['A','B'], ['first option', '4.69']
    for text,finish in [('A. 4.69','end_turn'), ('A. first option, actually B','end_turn'),
                        ('Answer: C','end_turn'), ('Answer: B','length'),
                        ('A. first option\n{"answer":"B"}','end_turn')]:
        assert explicit_answer(text,finish,labels,options)[0] is None
