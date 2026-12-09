import base64
import unittest

from app.server import credentials_ok, media_token, media_token_ok


def basic(user, pw):
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


class AuthTest(unittest.TestCase):
    def test_open_without_password(self):
        self.assertTrue(credentials_ok(None, "fb", ""))

    def test_requires_correct_credentials(self):
        self.assertTrue(credentials_ok(basic("fb", "s3cret"), "fb", "s3cret"))
        self.assertFalse(credentials_ok(basic("fb", "wrong"), "fb", "s3cret"))
        self.assertFalse(credentials_ok(None, "fb", "s3cret"))
        self.assertFalse(credentials_ok("Basic !!!", "fb", "s3cret"))

    def test_media_token_only_for_its_path(self):
        t = media_token("/media/abc/annotated.mp4", "s3cret")
        self.assertTrue(media_token_ok("/media/abc/annotated.mp4", t, "s3cret"))
        self.assertFalse(media_token_ok("/media/xyz/annotated.mp4", t, "s3cret"))
        self.assertFalse(media_token_ok("/", t, "s3cret"))
        self.assertFalse(media_token_ok("/media/abc/annotated.mp4", None, "s3cret"))


if __name__ == "__main__":
    unittest.main()
