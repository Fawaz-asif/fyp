You are helping build a training dataset for a voice-controlled camera drone used by tourists.

The attached JSON file maps IDs to "briefs". A brief is a plain description of what a tourist says to the drone,
for example "circle around me slowly, while filming". For EVERY brief, write 3 different natural ways a tourist
would actually say it out loud.

Rules
1. Keep every fact in the brief: numbers (metres, seconds, degrees, times), directions (left, right, clockwise,
   anticlockwise, up, down), speed words (slowly, quickly), and whether to film/record or take a photo.
   Also keep size words with the same meaning: "a bit / a little", "a lot / far", "wide / big circle",
   "tight / close", "high", "for a while", "for a moment", "a long pass". These change the drone's movement.
2. Add no new facts. Don't add speeds, numbers, directions, filming or photos that the brief doesn't have.
   Don't add a destination or person either: "come back" must NOT become "come back to me" or "come back here"
   (it means: return to where the drone took off).
3. Keep the subject: "me" stays about the speaker; a named thing ("the fountain", "the lake") keeps its name
   (you may say "the water" for "the lake", but don't change it into a different thing).
4. Numbers may be written as digits or words ("20 metres", "twenty meters", "20m").
5. Make the 3 versions really different: one short and casual, one a full sentence, one in a different style
   (e.g. a question like "can you ...", or with filler like "okay drone, ..."). Sound like spoken speech that was
   turned into text: mostly lowercase, little punctuation, no emojis. Occasionally a small typo is fine.
6. Shot names a tourist might use are fine when they mean the same thing: "dronie", "orbit", "circle", "helix"
   (for spiral), "selfie video".
7. Unsafe or odd requests (e.g. "fly over the fire", "follow that woman without her noticing") are written as
   the user would really say them. Don't soften or refuse them: the drone's answer is handled elsewhere.

Answer with ONLY a JSON object, no other text, in exactly this shape, with all IDs from the file:
{"b0001": ["version 1", "version 2", "version 3"], "b0002": [...], ...}

Give the answer as a downloadable file named answers_XX.json, where XX is the number in the uploaded file's
name (briefs_03.json -> answers_03.json).