// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import {
    Button,
    ButtonGroup,
    Content,
    Dialog,
    Divider,
    Flex,
    Heading,
    Item,
    NumberField,
    Picker,
    Switch,
    Text,
    TextField,
    toast,
} from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaRlTaskDescriptor, SchemaRlTrainJob } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';

interface TrainRLPolicyDialogProps {
    close: (job: SchemaRlTrainJob | undefined) => void;
}

const FALLBACK_TASKS: SchemaRlTaskDescriptor[] = [
    {
        id: 'velocity_rough_backlash',
        display_name: 'Velocity Walk (Rough + Backlash)',
        description: 'Rough terrain + +/-1 deg backlash + BAM M6 + 1 A metal-gear limits.',
        engine: 'microduck_duckvec',
        robot_type: 'MicroDuck_Biped',
        terrain: 'rough',
        backlash: true,
        policy_slot: 'walk',
        default_num_envs: 1024,
        default_max_iterations: 1500,
    },
    {
        id: 'velocity_backlash',
        display_name: 'Velocity Walk (Flat + Backlash)',
        description: 'Flat walking with +/-1 deg gearbox backlash and 1 A metal-gear limits.',
        engine: 'microduck_duckvec',
        robot_type: 'MicroDuck_Biped',
        terrain: 'flat',
        backlash: true,
        policy_slot: 'walk',
        default_num_envs: 2048,
        default_max_iterations: 1500,
    },
    {
        id: 'standup_backlash',
        display_name: 'Stand Up (Fall Recovery + Backlash)',
        description: 'Stand up from arbitrary fallen poses with full body-floor collisions.',
        engine: 'microduck_duckvec',
        robot_type: 'MicroDuck_Biped',
        terrain: 'flat',
        backlash: true,
        policy_slot: 'stand',
        default_num_envs: 1024,
        default_max_iterations: 1500,
    },
    {
        id: 'velstand_backlash',
        display_name: 'VelStand (Walk + Fall Recovery + Backlash)',
        description: 'Unified walking and automatic fall recovery in one hot-swappable policy.',
        engine: 'microduck_duckvec',
        robot_type: 'MicroDuck_Biped',
        terrain: 'flat',
        backlash: true,
        policy_slot: 'walk',
        default_num_envs: 1024,
        default_max_iterations: 2500,
    },
    {
        id: 'sitstand_backlash',
        display_name: 'Sit <-> Stand (+ Backlash)',
        description: 'Commanded sit/stand posture transitions with head tracking.',
        engine: 'microduck_duckvec',
        robot_type: 'MicroDuck_Biped',
        terrain: 'flat',
        backlash: true,
        policy_slot: 'sitstand',
        default_num_envs: 1024,
        default_max_iterations: 1500,
    },
];

export const TrainRLPolicyDialog = ({ close }: TrainRLPolicyDialogProps) => {
    const { project_id } = useProjectId();
    const { data: fetchedTasks = [] } = $api.useQuery('get', '/api/rl/tasks');
    const tasks = fetchedTasks.length > 0 ? fetchedTasks : FALLBACK_TASKS;

    const [selectedTaskId, setSelectedTaskId] = useState<string>('velocity_rough_backlash');
    const selectedTask = tasks.find((t) => t.id === selectedTaskId) ?? tasks[0];

    const [modelName, setModelName] = useState<string>('microduck_walk_intel');
    const [numEnvs, setNumEnvs] = useState<number>(selectedTask?.default_num_envs ?? 1024);
    const [maxIterations, setMaxIterations] = useState<number>(selectedTask?.default_max_iterations ?? 1500);
    const [device, setDevice] = useState<'auto' | 'xpu' | 'cpu'>('auto');
    const [mirrorLossCoeff, setMirrorLossCoeff] = useState<number>(0.5);
    const [domainRandomization, setDomainRandomization] = useState<boolean>(true);
    const [curriculum, setCurriculum] = useState<boolean>(true);
    const [metalGears, setMetalGears] = useState<boolean>(true);
    const [exportOpenVino, setExportOpenVino] = useState<boolean>(true);

    useEffect(() => {
        if (selectedTask) {
            setNumEnvs(selectedTask.default_num_envs ?? 1024);
            setMaxIterations(selectedTask.default_max_iterations ?? 1500);
        }
    }, [selectedTaskId]);

    const submitMutation = $api.useMutation('post', '/api/jobs:rl_train', {
        meta: { invalidates: [['get', '/api/jobs']] },
    });

    const handleSubmit = () => {
        if (!modelName.trim()) return;
        submitMutation.mutate(
            {
                body: {
                    project_id,
                    engine: selectedTask?.engine ?? 'microduck_duckvec',
                    task: selectedTask?.id ?? selectedTaskId,
                    robot_type: selectedTask?.robot_type ?? 'MicroDuck_Biped',
                    model_name: modelName.trim(),
                    num_envs: numEnvs,
                    max_iterations: maxIterations,
                    save_every: Math.min(250, maxIterations),
                    device,
                    seed: 0,
                    domain_randomization: domainRandomization,
                    curriculum,
                    metal_gears: metalGears,
                    mirror_loss_coeff: mirrorLossCoeff,
                    export_openvino: exportOpenVino,
                },
            },
            {
                onSuccess: (job) => {
                    toast.positive(`Started RL training job "${modelName.trim()}"`);
                    close(job.type === 'rl_training' ? job : undefined);
                },
                onError: (error) => {
                    toast.negative(getApiErrorMessage(error) ?? 'Failed to submit RL training job');
                },
            }
        );
    };

    return (
        <Dialog width='size-6000'>
            <Heading>Train MicroDuck RL Policy (Intel XPU / CPU)</Heading>
            <Divider />
            <Content>
                <Flex direction='column' gap='size-200'>
                    <Text UNSAFE_style={{ color: 'var(--spectrum-global-color-gray-700)', fontSize: '13px' }}>
                        Headless vectorized reinforcement learning using native MuJoCo + BAM M6 physics on Intel CPU
                        cores and PPO updates on Intel Arc XPU. No demonstration dataset or cameras required.
                    </Text>

                    <TextField
                        isRequired
                        label='Policy name'
                        width='100%'
                        value={modelName}
                        onChange={setModelName}
                    />

                    <Picker
                        isRequired
                        label='MicroDuck Task'
                        width='100%'
                        selectedKey={selectedTaskId}
                        onSelectionChange={(key) => {
                            if (key !== null) setSelectedTaskId(String(key));
                        }}
                    >
                        {tasks.map((task) => (
                            <Item key={task.id} textValue={task.display_name}>
                                <Text>{task.display_name}</Text>
                                <Text slot='description'>{task.description}</Text>
                            </Item>
                        ))}
                    </Picker>

                    <Flex gap='size-200'>
                        <NumberField
                            label='Parallel envs'
                            width='100%'
                            minValue={16}
                            maxValue={16384}
                            step={64}
                            value={numEnvs}
                            onChange={setNumEnvs}
                        />
                        <NumberField
                            label='PPO iterations'
                            width='100%'
                            minValue={10}
                            maxValue={50000}
                            step={100}
                            value={maxIterations}
                            onChange={setMaxIterations}
                        />
                    </Flex>

                    <Flex gap='size-200'>
                        <Picker
                            label='Intel Accelerator'
                            width='100%'
                            selectedKey={device}
                            onSelectionChange={(key) => {
                                if (key === 'auto' || key === 'xpu' || key === 'cpu') {
                                    setDevice(key);
                                }
                            }}
                        >
                            <Item key='auto'>Auto (Intel XPU if available)</Item>
                            <Item key='xpu'>Intel Arc / Data Center GPU (XPU)</Item>
                            <Item key='cpu'>Intel CPU only</Item>
                        </Picker>

                        <NumberField
                            label='Symmetry mirror loss'
                            width='100%'
                            minValue={0}
                            maxValue={2}
                            step={0.1}
                            value={mirrorLossCoeff}
                            onChange={setMirrorLossCoeff}
                        />
                    </Flex>

                    <Flex direction='column' gap='size-75'>
                        <Switch isSelected={domainRandomization} onChange={setDomainRandomization}>
                            Sim-to-real domain randomization (mass, CoM, friction, 6° IMU, pushes)
                        </Switch>
                        <Switch isSelected={curriculum} onChange={setCurriculum}>
                            Progressive curricula (action rate, standing ratio, head range, terrain)
                        </Switch>
                        <Switch isSelected={metalGears} onChange={setMetalGears}>
                            1 A supply current limit on 5 metal-gear XL330-M288-T joints
                        </Switch>
                        <Switch isSelected={exportOpenVino} onChange={setExportOpenVino}>
                            Export OpenVINO IR (.xml/.bin) alongside robot-ready ONNX (61→14)
                        </Switch>
                    </Flex>
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={() => close(undefined)}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isDisabled={!modelName.trim() || submitMutation.isPending}
                    onPress={handleSubmit}
                >
                    Start RL Training
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
