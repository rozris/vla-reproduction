import unittest
from beyond_eval.virtual_timebase import (VirtualControlClock, schedule_prediction,
                                           native_sensor_phase_s)


class TestVirtualTimebase(unittest.TestCase):
    def test_action_period_rounds_up_to_next_env_tick(self):
        clock = VirtualControlClock(.123, .05)
        events = []
        for tick in range(15):
            t = tick * .05
            if clock.due(t):
                scheduled, late = clock.pop(t)
                events.append((round(scheduled, 3), round(t, 3), round(late, 3)))
        self.assertEqual(events[:5], [(0., 0., 0.), (.123, .15, .027),
                                       (.246, .25, .004), (.369, .4, .031),
                                       (.492, .5, .008)])

    def test_sensor_default_two_ms_preserves_native_phase(self):
        evt = schedule_prediction(request_time_s=1., native_sample_time_s=.998,
            sensor_latency_ms=2, pipeline_wall_s=.4, inference_wall_s=.35)
        self.assertAlmostEqual(evt.available_time_s, 1.)
        self.assertAlmostEqual(evt.ready_time_s, 1.4)
        self.assertFalse(evt.due(1.35))
        self.assertTrue(evt.due(1.4))

    def test_custom_sensor_delay_moves_virtual_ready_event(self):
        evt = schedule_prediction(request_time_s=1., native_sample_time_s=.998,
            sensor_latency_ms=150, pipeline_wall_s=.4, inference_wall_s=.35)
        self.assertAlmostEqual(evt.available_time_s, 1.148)
        self.assertAlmostEqual(evt.ready_time_s, 1.548)

    def test_no_double_counting_of_concurrent_inference(self):
        # Inference interval [.3,.7] is completely inside the motion interval
        # [.2,1.0], so final virtual time is 1.0, not 1.4 seconds.
        evt = schedule_prediction(request_time_s=.3, native_sample_time_s=.298,
            sensor_latency_ms=2, pipeline_wall_s=.4, inference_wall_s=.35)
        self.assertAlmostEqual(max(1., evt.ready_time_s), 1.)
        self.assertAlmostEqual(evt.ready_time_s, .7)

    def test_reject_period_below_integration_tick(self):
        with self.assertRaises(ValueError):
            VirtualControlClock(.03, .05)

    def test_reject_negative_latency(self):
        with self.assertRaises(ValueError):
            schedule_prediction(request_time_s=0., native_sample_time_s=-.002,
                sensor_latency_ms=-2, pipeline_wall_s=.3, inference_wall_s=.2)

    def test_native_sensor_phase_reads_model_not_controller_timestep(self):
        class E:
            model_timestep=.002
            control_timestep=.05
        self.assertAlmostEqual(native_sensor_phase_s(E()), .002)


if __name__ == '__main__': unittest.main()
