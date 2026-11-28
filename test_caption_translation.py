import unittest
from unittest.mock import Mock

from caption_translation import CaptionTranslator


class CaptionTranslationTests(unittest.TestCase):
    def test_reuses_successful_translation(self):
        provider = Mock()
        provider.translate.return_value = 'Un perro'
        translator = CaptionTranslator(provider)
        self.assertEqual(translator.translate('a dog'), 'Un perro')
        self.assertEqual(translator.translate('a dog'), 'Un perro')
        provider.translate.assert_called_once_with('a dog')

    def test_failure_does_not_poison_later_translations(self):
        provider = Mock()
        provider.translate.side_effect = [RuntimeError('Model unavailable'), 'Un perro']
        translator = CaptionTranslator(provider)
        with self.assertRaises(RuntimeError):
            translator.translate('a dog')
        self.assertEqual(provider.translate.call_count, 1)
        self.assertEqual(translator.translate('a dog'), 'Un perro')

    def test_does_not_cache_empty_results(self):
        provider = Mock()
        provider.translate.side_effect = [None, 'Un perro']
        translator = CaptionTranslator(provider)
        with self.assertRaises(ValueError):
            translator.translate('a dog')
        self.assertEqual(translator.translate('a dog'), 'Un perro')


if __name__ == '__main__':
    unittest.main()
