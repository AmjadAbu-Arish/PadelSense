import sys
import main

# Mock stdin
class MockStdin:
    def isatty(self):
        return False
sys.stdin = MockStdin()
