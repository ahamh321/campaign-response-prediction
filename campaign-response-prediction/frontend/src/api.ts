import axios from 'axios'
import type { Client, Metrics, Prediction } from './types'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000',
  timeout: 15000,
  headers: { 'Content-Type': 'application/json' },
})
export async function getHealth() { return (await api.get('/health')).data }
export async function getReadiness() { return (await api.get('/ready')).data }
export async function getMetrics() {
  const response = await api.get<{ metrics: Metrics }>('/model/metrics')
  return response.data.metrics
}
export async function predict(client: Client) {
  return (await api.post<Prediction>('/predict', client)).data
}
export async function predictBatch(clients: Client[]) {
  return (await api.post<{ predictions: Prediction[]; count: number }>('/predict/batch', { clients })).data
}
export function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (detail) return JSON.stringify(detail)
    return error.code === 'ECONNABORTED' ? 'The API request timed out.' : 'Cannot reach the API. Check that the backend is running.'
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}
