"""
predict.py
----------
Inference service pipeline.
Loads preprocessor and champion model artifacts to serve single or batch predictions.
"""

from typing import Any, Dict
from src.preprocessing import DataPreprocessor
from src.train import RidgeRegressionModel


class PredictionPipeline:
    """Production inference service connecting raw student data to model predictions."""

    def __init__(
        self,
        model_path: str = "models/model.pkl",
        preprocessor_path: str = "models/preprocessor.pkl",
    ):
        self.preprocessor = DataPreprocessor.load(preprocessor_path)
        self.model = RidgeRegressionModel.load(model_path)

    def predict_student(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Takes raw student attributes, executes inference, and generates academic feedback.
        """
        # Transform raw features using trained preprocessor
        feature_vector = self.preprocessor.transform(student_data)

        # Predict score
        raw_prediction = float(self.model.predict(feature_vector)[0])
        score = round(raw_prediction, 1)

        # Performance categorization
        if score >= 90:
            grade = "A+"
            performance_band = "Outstanding Mastery"
            badge_color = "success"
        elif score >= 80:
            grade = "A"
            performance_band = "Excellent Performance"
            badge_color = "primary"
        elif score >= 70:
            grade = "B"
            performance_band = "Good Competency"
            badge_color = "info"
        elif score >= 60:
            grade = "C"
            performance_band = "Satisfactory"
            badge_color = "warning"
        elif score >= 50:
            grade = "D"
            performance_band = "Passing Grade"
            badge_color = "secondary"
        else:
            grade = "F"
            performance_band = "Requires Targeted Support"
            badge_color = "danger"

        # Actionable insights generator
        insights = []
        reading_score = float(student_data.get("reading_score", 0))
        writing_score = float(student_data.get("writing_score", 0))
        test_prep = str(student_data.get("test_preparation_course", "none")).lower()

        if test_prep == "none":
            insights.append("Completing a structured test preparation course typically boosts quantitative outcomes by 4-6 points.")
        else:
            insights.append("Completion of a test preparation course positively reinforces consistent problem-solving.")

        if abs(reading_score - writing_score) <= 5:
            insights.append("Balanced verbal and literacy skills provide a stable foundation for analytical tasks.")
        elif reading_score > writing_score + 10:
            insights.append("Strong reading comprehension can be leveraged by focusing on structured written solution steps.")

        if score >= 80:
            insights.append("Eligible for advanced STEM and honors mathematics placement tracks.")
        else:
            insights.append("Focusing on weekly problem sets will help reinforce core numerical principles.")

        return {
            "predicted_score": score,
            "grade": grade,
            "performance_band": performance_band,
            "badge_color": badge_color,
            "insights": insights,
            "input_summary": student_data,
        }


if __name__ == "__main__":
    # Test with sample student
    pipeline = PredictionPipeline()
    sample_student = {
        "gender": "female",
        "race_ethnicity": "group C",
        "parental_level_of_education": "bachelor's degree",
        "lunch": "standard",
        "test_preparation_course": "completed",
        "reading_score": 85,
        "writing_score": 88,
    }
    result = pipeline.predict_student(sample_student)
    print("\n--- SAMPLE PREDICTION RESULT ---")
    print(f"Predicted Math Score: {result['predicted_score']} / 100")
    print(f"Grade: {result['grade']} ({result['performance_band']})")
    print("Actionable Insights:")
    for insight in result["insights"]:
        print(f"  • {insight}")
