import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from engine import agent_runtime as runtime


FIXTURE = Path(__file__).resolve().parents[1] / '.agent_runs' / 'local-test-A'
# Independent reference, keyed by question rather than output order.
CENTERS = {1: (.601, .113), 2: (.643, .187), 3: (.715, .320),
           4: (.647, .420), 5: (.620, .552), 6: (.543, .618),
           101: (.643, .750), 102: (.629, .807), 103: (.713, .852),
           104: (.578, .887), 105: (.418, .922)}


class PlacementRegression(unittest.TestCase):
    def test_choice_lock_survives_competing_ocr_option(self):
        box = [.59, .19, .63, .21]
        item = {'q': 1, 'type': 'choice', 'box': box.copy(), 'y': .20}
        option = {'text': 'B. 12', 'x0': .24, 'x1': .34, 'y': .23, 'h': .012}
        commands = runtime._commands_from_plan([item], [{'answer': 'B'}],
                    np.full((800, 600), 255, np.uint8), lines=[dict(option, items=[option])])
        cmd, = commands['items']
        self.assertEqual(cmd['text'], 'B')
        self.assertEqual(cmd['lock'], box)

    def test_long_fill_cannot_expand_lock_into_free_space(self):
        box = [.41, .59, .46, .61]
        answer = '12345678901234567890123456'
        item = {'q': 2, 'type': 'fill', 'box': box.copy(), 'y': .60}
        cmd, = runtime._commands_from_plan([item], [{'answer': answer}],
                                           np.full((800, 600), 255, np.uint8))['items']
        self.assertEqual(cmd['text'], answer)
        self.assertEqual(cmd['lock'], box)

    def test_invalid_answers_emit_no_commands(self):
        for typ, solution in [('choice', {'answer': 'AB'}), ('choice', {'answer': '无法判断'}),
                              ('fill', {'answer': '无效题'}), ('fill', {'answer': '  '}),
                              ('work', {'lines': ['x=1', '无法判断']})]:
            with self.subTest(typ=typ, solution=solution):
                item = {'q': 1, 'type': typ, 'box': [.1, .2, .8, .4]}
                self.assertEqual(runtime._commands_from_plan([item], [solution])['items'], [])

    @unittest.skipUnless(FIXTURE.exists(), '本地回归夹具未随仓库分发')
    def test_local_test_a_relocates_all_question_centers(self):
        questions = json.loads((FIXTURE / 'document.json').read_text(encoding='utf-8'))['questions']
        gray = cv2.imdecode(np.frombuffer((FIXTURE / 'scan.png').read_bytes(), np.uint8),
                            cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(gray)
        lines = runtime._ocr_lines(runtime._enhance_gray(gray))
        self.assertTrue(lines, '本地 OCR 未返回扫描行')
        items = runtime._plan_items(questions, *runtime._scan_layout_gray(gray), gray, lines)
        self.assertCountEqual([it['q'] for it in items], CENTERS.keys())
        for it in items:
            with self.subTest(q=it['q']):
                self.assertFalse(it.get('skip'))
                x0, y0, x1, y1 = it['box']
                x, y = CENTERS[it['q']]
                # Within 0.5% of each page dimension (about 6 x 9 pixels).
                self.assertAlmostEqual((x0 + x1) / 2, x, delta=.005)
                self.assertAlmostEqual((y0 + y1) / 2, y, delta=.005)

    @unittest.skipUnless((FIXTURE.parent / 'mx5g9soz-kt66uw' /
                           '18fa4239bd20657389a02ad2be171f19.jpg').exists(),
                         '本地回归夹具未随仓库分发')
    def test_restarted_numbers_and_missing_choice_on_continuation_page(self):
        image = FIXTURE.parent / 'mx5g9soz-kt66uw' / '18fa4239bd20657389a02ad2be171f19.jpg'
        gray = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        text = '(6) 曲率 K=____，dR/dS=____。\n(7) 共同纵坐标是____。\n(8) 在 x=____ 时取得极小值。\n2. 选择题：\n(4) 下列各式哪些是渐近线？\n(A) 都不是 (B) 全是\n(6) 则必有（ ）。\n(A) b=4d (B) b=-4d'
        questions = runtime._questions_from_glm(text, gray)
        pending = []
        items = runtime._plan_items(questions, *runtime._scan_layout_gray(gray), gray,
                                    runtime._ocr_lines(runtime._enhance_gray(gray)), pending)
        by_id = {it['q']: it for it in items}
        self.assertEqual(set(by_id), {6, 7, 8, 206})
        blanks = by_id[6]['blanks']
        self.assertEqual(len(blanks), 2)
        self.assertLess(blanks[0][2], blanks[1][0])
        self.assertTrue(all(.08 < b[3] < .10 for b in blanks))
        self.assertTrue(.63 < by_id[206]['y'] < .67)
        self.assertEqual([e['q'] for e in pending], [204])
        self.assertNotIn('box', pending[0])

    def test_blank_scan_cannot_produce_a_writable_plan(self):
        for typ in ('choice', 'fill'):
            with self.subTest(typ=typ), tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp)
                scan = ws / 'scan.png'
                scan.write_bytes(cv2.imencode('.png', np.full((800, 600), 255, np.uint8))[1].tobytes())
                q = {'q': 1, 'type': typ, 'stem': '1. f(0) = ?', 'x': .6, 'y': .5,
                     'area': {'x': .55, 'y': .49, 'w': .10, 'h': .02}}
                if typ == 'choice':
                    q['options'] = [['A', '0'], ['B', '1']]
                with patch.object(runtime, '_vision_cfg', return_value={}), \
                     patch.object(runtime, '_make_scan', return_value=(scan, scan, None)), \
                     patch.object(runtime, '_local_ocr_json', return_value={'questions': [q]}), \
                     patch.object(runtime, '_ocr_lines', return_value=[]):
                    status = runtime.run_scan(scan, '', ws, ocr='local')
                if typ == 'fill':
                    # 没有槽位的填空题按人工答案块处理：允许扫描成功，但不得自动落笔
                    self.assertEqual(status, 0)
                else:
                    self.assertNotEqual(status, 0, '无定位证据却报告扫描成功')
                if (ws / 'plan.json').exists():
                    items = json.loads((ws / 'plan.json').read_text(encoding='utf-8'))['items']
                    commands = runtime._commands_from_plan(items, [{'answer': 'B'}] * len(items))
                    self.assertFalse(commands['items'], '无定位证据却生成了落笔命令')
