// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { DialogContainer } from '@geti-ui/ui';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaRlTrainJobPayloadOutput } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { RLJobsList } from '../rl-jobs/rl-jobs-list';
import { TrainRLPolicyDialog } from './train-rl-dialog';

const PROJECT_ID = '11111111-1111-1111-1111-111111111111';

describe('TrainRLPolicyDialog & RLJobsList', () => {
    it('loads RL tasks and submits a MicroDuck RL training job with no dataset', async () => {
        let submittedBody: SchemaRlTrainJobPayloadOutput | null = null;
        const onClose = rs.fn();

        server.use(
            http.get('/api/rl/tasks', () =>
                HttpResponse.json([
                    {
                        id: 'velocity_rough_backlash',
                        display_name: 'Velocity Walk (Rough + Backlash)',
                        description: 'Rough terrain + backlash + BAM M6',
                        engine: 'microduck_duckvec',
                        robot_type: 'MicroDuck_Biped',
                        terrain: 'rough',
                        backlash: true,
                        policy_slot: 'walk',
                        default_num_envs: 1024,
                        default_max_iterations: 1500,
                    },
                    {
                        id: 'velstand_backlash',
                        display_name: 'VelStand (Walk + Fall Recovery + Backlash)',
                        description: 'Unified walk + fall recovery',
                        engine: 'microduck_duckvec',
                        robot_type: 'MicroDuck_Biped',
                        terrain: 'flat',
                        backlash: true,
                        policy_slot: 'walk',
                        default_num_envs: 1024,
                        default_max_iterations: 2500,
                    },
                ])
            ),
            http.post('/api/jobs:rl_train', async ({ request }) => {
                submittedBody = (await request.json()) as SchemaRlTrainJobPayloadOutput;
                return HttpResponse.json({
                    id: '22222222-2222-2222-2222-222222222222',
                    project_id: PROJECT_ID,
                    type: 'rl_training',
                    status: 'pending',
                    progress: 0,
                    message: 'RL training job submitted',
                    issues: [],
                    payload: submittedBody,
                });
            })
        );

        render(
            <DialogContainer onDismiss={() => onClose(undefined)}>
                <TrainRLPolicyDialog close={onClose} />
            </DialogContainer>,
            {
                route: `/projects/${PROJECT_ID}/models`,
                path: '/projects/:project_id/models',
            }
        );

        const startButton = await screen.findByRole('button', { name: 'Start RL Training' });
        await userEvent.click(startButton);

        await waitFor(() => {
            expect(submittedBody).not.toBeNull();
        });
        expect(submittedBody).toMatchObject({
            project_id: PROJECT_ID,
            engine: 'microduck_duckvec',
            task: 'velocity_rough_backlash',
            robot_type: 'MicroDuck_Biped',
            model_name: 'microduck_walk_intel',
            export_openvino: true,
        });
        expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('renders active and completed MicroDuck RL runs with exported artifact paths', () => {
        const onViewLogs = rs.fn();
        render(
            <RLJobsList
                jobs={[
                    {
                        id: '33333333-3333-3333-3333-333333333333',
                        project_id: PROJECT_ID,
                        type: 'rl_training',
                        status: 'completed',
                        progress: 100,
                        message: 'Exported policy.onnx',
                        issues: [],
                        extra_info: {
                            onnx_path: '/runs/policy.onnx',
                            openvino_xml_path: '/runs/policy_openvino.xml',
                        },
                        payload: {
                            project_id: PROJECT_ID,
                            engine: 'microduck_duckvec',
                            task: 'velstand_backlash',
                            robot_type: 'MicroDuck_Biped',
                            model_name: 'duck_velstand_v1',
                            num_envs: 1024,
                            max_iterations: 2500,
                            save_every: 250,
                            device: 'xpu',
                            seed: 0,
                            domain_randomization: true,
                            curriculum: true,
                            metal_gears: true,
                            mirror_loss_coeff: 0.5,
                            export_openvino: true,
                        },
                    },
                ]}
                onViewLogs={onViewLogs}
            />,
            {
                route: `/projects/${PROJECT_ID}/models`,
                path: '/projects/:project_id/models',
            }
        );

        expect(screen.getByText('MicroDuck RL Training Runs')).toBeInTheDocument();
        expect(screen.getByText('duck_velstand_v1')).toBeInTheDocument();
        expect(screen.getByText(/ONNX \(robotd\): \/runs\/policy\.onnx/)).toBeInTheDocument();
        expect(screen.getByText(/OpenVINO IR: \/runs\/policy_openvino\.xml/)).toBeInTheDocument();
    });
});
