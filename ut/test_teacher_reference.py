"""Reference provenance checks, without downloading or starting the Teacher."""

from pathlib import Path
import unittest

from runtime.teacher.model import load_settings


ROOT = Path(__file__).resolve().parents[1]


class TeacherReferenceTests(unittest.TestCase):
    def test_grounded_comment_teacher_protocol_stays_frozen(self):
        settings = load_settings(ROOT / "runtime/teacher/qwen35-grounded.yaml")
        self.assertEqual(settings["revision"],
                         "gguf-fbd008d255a970393351950603e60693bc2be607b92f17443b2bb2ec69624cae")
        self.assertEqual(settings["model"].size_bytes, 7458301152)
        self.assertEqual(settings["model"].sha256,
                         "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59")


if __name__ == "__main__":
    unittest.main()
