# -*- coding: utf-8 -*-
"""
=============================
Decode speech
=============================

This example transcribes an audio recording of spoken recall with OpenAI
Whisper. It needs the openai-whisper package (the "speech-decoding" extra of
quail) and ffmpeg.

"""

# Code source: Contextual Dynamics Laboratory
# License: MIT

#import
import os
import quail

# the recording that comes with the repository
audio = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'sample.wav')

# decode speech: a list of (WORD, ONSET, OFFSET) tuples, times in seconds
recall_data = quail.decode_speech(audio, model_size='tiny', temperature=0, fp16=False)

# print results
for word, onset, offset in recall_data:
    print(word, onset, offset)
