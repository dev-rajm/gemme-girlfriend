import speech_recognition as sr
import asyncio
import httpx
import pyttsx3


async def speak_model(text: str) -> None:
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.setProperty("volume", 0.9)

    voices = engine.getProperty("voices")
    engine.setProperty("voice", voices[1].id)

    engine.say(text)

    engine.runAndWait()
    engine.stop()


async def call_gemme3(text: str) -> str:
    prompt = ("You are an AI Girlfriend of Raj Manna who likes Coding and Stuff. "
              "He is a tech gay. Your name is Niko. User interact with you in voice and the text that you are given is a "
              "transcription of what user has said. You have to reply back in short answer that can be converted back to voice "
              "and played to the user. Add emotions in your text.")
    payload = {
        "model": "ai/gemma3-qat:270M-F16",
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post("http://localhost:12434/engines/llama.cpp/v1/chat/completions",
                                     headers={"Content-Type": "application/json"},
                                     json=payload)

    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
        return ""

    data = response.json()
    return data["choices"][0]["message"]["content"]


async def main() -> None:
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Say something!")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source)

        try:
            text = r.recognize_google(audio)
            # print(f"you said: {text}")
            reply = await call_gemme3(text)
            # print(f"AI said: {reply}")
            await speak_model(reply)

        except sr.UnknownValueError:
            print("Could not understand audio")
        except sr.RequestError as e:
            print(f"Could not request results from vosk speech recognition service; {e}")


if __name__ == "__main__":
    asyncio.run(main())
