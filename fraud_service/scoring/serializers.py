"""
DRF Serializers for Fraud Scoring Endpoint
==========================================
Enforces strict payload validation and standardized API responses.
"""

from rest_framework import serializers


class ScoreRequestSerializer(serializers.Serializer):
    transaction_id = serializers.CharField(
        max_length=64,
        required=True,
        help_text="Unique external transaction identifier used as an idempotency key."
    )
    user_id = serializers.CharField(
        max_length=64,
        required=True,
        help_text="Unique customer identifier."
    )
    amount = serializers.FloatField(
        min_value=0.0,
        required=True,
        help_text="Transaction monetary amount in base currency."
    )
    V1 = serializers.FloatField(required=True)
    V2 = serializers.FloatField(required=True)
    V3 = serializers.FloatField(required=True)
    V4 = serializers.FloatField(required=True)
    V5 = serializers.FloatField(required=True)
    V6 = serializers.FloatField(required=True)
    V7 = serializers.FloatField(required=True)
    V8 = serializers.FloatField(required=True)
    V9 = serializers.FloatField(required=True)
    V10 = serializers.FloatField(required=True)
    V11 = serializers.FloatField(required=True)
    V12 = serializers.FloatField(required=True)
    V13 = serializers.FloatField(required=True)
    V14 = serializers.FloatField(required=True)
    V15 = serializers.FloatField(required=True)
    V16 = serializers.FloatField(required=True)
    V17 = serializers.FloatField(required=True)
    V18 = serializers.FloatField(required=True)
    V19 = serializers.FloatField(required=True)
    V20 = serializers.FloatField(required=True)
    V21 = serializers.FloatField(required=True)
    V22 = serializers.FloatField(required=True)
    V23 = serializers.FloatField(required=True)
    V24 = serializers.FloatField(required=True)
    V25 = serializers.FloatField(required=True)
    V26 = serializers.FloatField(required=True)
    V27 = serializers.FloatField(required=True)
    V28 = serializers.FloatField(required=True)


class ScoreResponseSerializer(serializers.Serializer):
    transaction_id = serializers.CharField()
    user_id = serializers.CharField()
    fraud_probability = serializers.FloatField()
    decision = serializers.CharField()
    mode = serializers.CharField()
    staleness_seconds = serializers.FloatField(allow_null=True)
    features = serializers.DictField()
    model_version = serializers.CharField()
    latency_ms = serializers.FloatField()
    idempotent_replay = serializers.BooleanField(default=False)
