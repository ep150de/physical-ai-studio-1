// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import { ActionButton, Button, Flex, Heading, ProgressBar, StatusLight, Text, View } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaRlTrainJob } from '../../../api/openapi-spec';
import { RLJobMetricsContent } from '../metrics/metrics';

interface RLJobsListProps {
    jobs: SchemaRlTrainJob[];
    onViewLogs: (jobId: string) => void;
}

const statusVariant = (status: string): 'positive' | 'negative' | 'notice' | 'neutral' => {
    if (status === 'completed') return 'positive';
    if (status === 'failed') return 'negative';
    if (status === 'running' || status === 'pending') return 'notice';
    return 'neutral';
};

export const RLJobsList = ({ jobs, onViewLogs }: RLJobsListProps) => {
    const [expandedJobId, setExpandedJobId] = useState<string | null>(null);

    const interruptMutation = $api.useMutation('post', '/api/jobs/{job_id}:interrupt', {
        meta: { invalidates: [['get', '/api/jobs']] },
    });

    if (jobs.length === 0) {
        return null;
    }

    const sorted = jobs.toSorted((a, b) => {
        const ta = a.created_at ? new Date(a.created_at).getTime() : 0;
        const tb = b.created_at ? new Date(b.created_at).getTime() : 0;
        return tb - ta;
    });

    return (
        <View>
            <Heading level={4} marginBottom='size-150'>
                MicroDuck RL Training Runs
            </Heading>
            <Flex direction='column' gap='size-150'>
                {sorted.map((job) => {
                    const id = job.id ?? '';
                    const isActive = job.status === 'running' || job.status === 'pending';
                    const isExpanded = expandedJobId === id;
                    const extra = (job.extra_info ?? {}) as Record<string, unknown>;
                    const onnxPath = typeof extra.onnx_path === 'string' ? extra.onnx_path : null;
                    const ovPath = typeof extra.openvino_xml_path === 'string' ? extra.openvino_xml_path : null;

                    return (
                        <View
                            key={id}
                            backgroundColor='gray-75'
                            borderColor='gray-300'
                            borderWidth='thin'
                            borderRadius='medium'
                            padding='size-200'
                        >
                            <Flex direction='column' gap='size-150'>
                                <Flex justifyContent='space-between' alignItems='center' wrap='wrap' gap='size-150'>
                                    <Flex direction='column' gap='size-50'>
                                        <Flex alignItems='center' gap='size-150'>
                                            <Text UNSAFE_style={{ fontWeight: 600 }}>{job.payload.model_name}</Text>
                                            <StatusLight variant={statusVariant(job.status ?? 'pending')}>
                                                {job.status}
                                            </StatusLight>
                                        </Flex>
                                        <Text
                                            UNSAFE_style={{
                                                color: 'var(--spectrum-global-color-gray-700)',
                                                fontSize: '12px',
                                            }}
                                        >
                                            {job.payload.robot_type} · {job.payload.task} · {job.payload.num_envs} envs ·{' '}
                                            {job.payload.device?.toUpperCase()}
                                            {job.message ? ` · ${job.message}` : ''}
                                        </Text>
                                    </Flex>

                                    <Flex gap='size-100' alignItems='center'>
                                        <ActionButton onPress={() => setExpandedJobId(isExpanded ? null : id)}>
                                            {isExpanded ? 'Hide metrics' : 'Show RL metrics'}
                                        </ActionButton>
                                        <ActionButton onPress={() => onViewLogs(id)}>Logs</ActionButton>
                                        {isActive && (
                                            <Button
                                                variant='negative'
                                                onPress={() =>
                                                    interruptMutation.mutate({ params: { path: { job_id: id } } })
                                                }
                                            >
                                                Stop
                                            </Button>
                                        )}
                                    </Flex>
                                </Flex>

                                {isActive && (
                                    <ProgressBar
                                        label='Training progress'
                                        value={job.progress ?? 0}
                                        width='100%'
                                        showValueLabel
                                    />
                                )}

                                {(onnxPath || ovPath) && (
                                    <Flex direction='column' gap='size-50'>
                                        {onnxPath && (
                                            <Text UNSAFE_style={{ fontSize: '12px' }}>ONNX (robotd): {onnxPath}</Text>
                                        )}
                                        {ovPath && (
                                            <Text UNSAFE_style={{ fontSize: '12px' }}>OpenVINO IR: {ovPath}</Text>
                                        )}
                                    </Flex>
                                )}

                                {isExpanded && id && <RLJobMetricsContent jobId={id} />}
                            </Flex>
                        </View>
                    );
                })}
            </Flex>
        </View>
    );
};
