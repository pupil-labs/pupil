"""
(*)~---------------------------------------------------------------------------
Pupil - eye tracking platform
Copyright (C) Pupil Labs

Distributed under the terms of the GNU
Lesser General Public License (LGPL v3.0).
See COPYING and COPYING.LESSER for license details.
---------------------------------------------------------------------------~(*)
"""
import pytest
from gaze_mapping.notifications import (
    CalibrationFailureNotification,
    CalibrationResultNotification,
    CalibrationSetupNotification,
    CalibrationSuccessNotification,
)


def test_success_notification_serialization():
    cls = CalibrationSuccessNotification

    serialized_sample_1 = {
        "subject": "calibration.successful",
        "gazer_class_name": "FooGazer",
        "timestamp": 123.456,
        "record": True,
    }
    serialized_sample_2 = {
        "subject": "calibration.successful",
        "gazer_class_name": "BazGazer",
        "timestamp": 123.456,
    }

    _test_notification_serialization(
        cls=cls,
        valid_samples=[
            serialized_sample_1,
            serialized_sample_2,
        ],
        invalid_samples=[
            {
                "subject": "calibration.successful.xyz",
                "gazer_class_name": "BazGazer",
                "timestamp": 123.456,
            },
            # TODO: Add samples with type missmatch
        ],
    )

    deserialized_sample_1 = cls.from_dict(serialized_sample_1)

    assert deserialized_sample_1.subject == "calibration.successful"
    assert deserialized_sample_1.gazer_class_name == "FooGazer"
    assert deserialized_sample_1.timestamp == 123.456
    assert deserialized_sample_1.record == True

    deserialized_sample_2 = cls.from_dict(serialized_sample_2)

    assert deserialized_sample_2.subject == "calibration.successful"
    assert deserialized_sample_2.gazer_class_name == "BazGazer"
    assert deserialized_sample_2.timestamp == 123.456
    assert deserialized_sample_2.record == False  # default


def test_failure_notification_serialization():
    cls = CalibrationFailureNotification

    serialized_sample = {
        "subject": "calibration.failed",
        "reason": "Not enough ref points",
        "gazer_class_name": "FooGazer",
        "timestamp": 123.456,
    }

    _test_notification_serialization(
        cls=cls,
        valid_samples=[serialized_sample],
        invalid_samples=[
            {**serialized_sample, "subject": "calibration.successful"},
        ],
    )

    deserialized_sample = cls.from_dict(serialized_sample)

    assert deserialized_sample.subject == "calibration.failed"
    assert deserialized_sample.reason == "Not enough ref points"
    assert deserialized_sample.gazer_class_name == "FooGazer"
    assert deserialized_sample.timestamp == 123.456
    assert deserialized_sample.record == False  # default


def test_setup_notification_serialization():
    cls = CalibrationSetupNotification

    calib_data = {
        "ref_list": [{"norm_pos": (0.5, 0.5), "timestamp": 1.0}],
        "pupil_list": [{"norm_pos": (0.4, 0.6), "timestamp": 1.0}],
    }
    serialized_sample = {
        "subject": "calibration.setup.v2",
        "version": 2,
        "gazer_class_name": "Gazer2D",
        "timestamp": 123.456,
        "calib_data": calib_data,
        "record": True,
    }

    _test_notification_serialization(
        cls=cls,
        valid_samples=[serialized_sample],
        invalid_samples=[
            {**serialized_sample, "subject": "calibration.setup.v1"},
            {**serialized_sample, "version": 1},
        ],
    )

    deserialized_sample = cls.from_dict(serialized_sample)

    assert deserialized_sample.subject == "calibration.setup.v2"
    assert deserialized_sample.version == 2
    assert deserialized_sample.gazer_class_name == "Gazer2D"
    assert deserialized_sample.timestamp == 123.456
    assert deserialized_sample.calib_data["ref_list"] == calib_data["ref_list"]
    assert deserialized_sample.calib_data["pupil_list"] == calib_data["pupil_list"]
    assert deserialized_sample.record == True


def test_result_notification_serialization():
    cls = CalibrationResultNotification

    serialized_sample = {
        "subject": "calibration.result.v2",
        "version": 2,
        "gazer_class_name": "Gazer2D",
        "timestamp": 123.456,
        "params": {"right_model": {"coefs": [0.1, 0.2]}},
    }

    _test_notification_serialization(
        cls=cls,
        valid_samples=[serialized_sample],
        invalid_samples=[
            {**serialized_sample, "subject": "calibration.result.v1"},
            {**serialized_sample, "version": 1},
        ],
    )

    deserialized_sample = cls.from_dict(serialized_sample)

    assert deserialized_sample.subject == "calibration.result.v2"
    assert deserialized_sample.version == 2
    assert deserialized_sample.gazer_class_name == "Gazer2D"
    assert deserialized_sample.timestamp == 123.456
    assert deserialized_sample.params == {"right_model": {"coefs": [0.1, 0.2]}}
    assert deserialized_sample.record == False  # default


### Private helpers


def _test_notification_serialization(cls, valid_samples, invalid_samples):
    deserialized_notifications = []

    # Test deserialization successful for valid samples
    for serialized in valid_samples:
        deserialized = cls.from_dict(serialized)
        deserialized_notifications.append(deserialized)

    # Test deserialization unsuccessful for invalid samples
    for serialized in invalid_samples:
        with pytest.raises(ValueError):
            _ = cls.from_dict(serialized)

    serialized_notifications = []

    # Test serialization successful for valid deserialized samples
    for deserialized in deserialized_notifications:
        serialized = deserialized.as_dict()
        serialized_notifications.append(serialized)

    # Sanity check
    assert (
        len(valid_samples)
        == len(serialized_notifications)
        == len(deserialized_notifications)
    )
    assert valid_samples is not serialized_notifications

    # Assert deserialization-serialization rountrip produces the same result as input
    for sample, serialized in zip(valid_samples, serialized_notifications):
        assert sample == _dict_subset(serialized, sample)


def _dict_subset(origin: dict, subset: dict) -> dict:
    return {k: origin[k] for k in subset}
