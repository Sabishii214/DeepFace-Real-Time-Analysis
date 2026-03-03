from collections import deque, Counter

class Smoother:
    def __init__(self, window=4):
        self.window = window
        self.age_window = deque(maxlen=window)
        self.gender_window = deque(maxlen=window)
        self.emotion_window = deque(maxlen=window)
        self.race_window = deque(maxlen=window)

    def update(self, age, gender, emotion, race):
        # Filter invalid values so they don't poison smoothing
        if isinstance(age, (int, float)) and age > 0:
            self.age_window.append(age)

        if gender and gender != "N/A":
            self.gender_window.append(gender)

        if emotion and emotion != "N/A":
            self.emotion_window.append(emotion)

        if race and race != "N/A":
            self.race_window.append(race)

    def _mode(self, window):
        if not window:
            return "N/A"
        return Counter(window).most_common(1)[0][0]

    def get_smoothed(self):
        smoothed_age = (
            int(sum(self.age_window) / len(self.age_window))
            if self.age_window else "N/A"
        )

        smoothed_gender = self._mode(self.gender_window)
        smoothed_emotion = self._mode(self.emotion_window)
        smoothed_race = self._mode(self.race_window)

        return smoothed_age, smoothed_gender, smoothed_emotion, smoothed_race

    def reset(self):
        """Call this when the face disappears for a while."""
        self.age_window.clear()
        self.gender_window.clear()
        self.emotion_window.clear()
        self.race_window.clear()
