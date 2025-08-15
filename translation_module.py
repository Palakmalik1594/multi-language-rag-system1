from langdetect import detect
from transformers import pipeline

translator_to_en = pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def translate_to_english(text):
    if detect_language(text) == "en":
        return text
    return translator_to_en(text)[0]['translation_text']

def translate_from_english(text, target_lang):
    if target_lang == "en":
        return text
    model_name = f"Helsinki-NLP/opus-mt-en-{target_lang}"
    translator = pipeline("translation", model=model_name)
    return translator(text)[0]['translation_text']
