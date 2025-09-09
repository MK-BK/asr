from RealtimeSTT import AudioToTextRecorder
from openai import OpenAI

if __name__ == '__main__':
    recorder = AudioToTextRecorder(model="funasr/paraformer-zh")

    def main():
        """Main translation loop."""

        while True:
            print("\nSay something!")

            user_text = recorder.text()
            print(f"原文: {user_text}")
    main()