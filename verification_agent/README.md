# Rule-Based Verification Agent

## 1. Objetivo
Añadir un agente verificador a Search-o1 que permita detectar respuestas potencialmente incorrectas y realizar acciones correctivas en función del problema identificado.

## 2. Análisis inicial de errores
| Métrica | Resultado |
|---|---:|
| Total de queries | 169 |
| Respuestas correctas | 12 |
| Respuestas incorrectas | 157 |
| Exact Match | 7.10% |
| Media de búsquedas por query | 1.207 |
| Media de búsquedas fallidas por query | 0.509 |

## 3. Reglas implementadas
Identificamos cinco posibles problemas y implementamos una regla para detectar cada uno.

| ID | Regla | Descripción | Queries afectadas |
|---|---|---|---:|
| R1 | No search | No se realizan búsquedas | 85 (50.30%) |
| R2 | All searches failed | Ninguna búsqueda proporciona información considerada útil | 17 (10.06%) |
| R3 | Assumption keywords | Posibles suposiciones o datos inventados | 57 (33.73%) |
| R4 | Malformed search | Tokens de búsqueda mal formados | 12 (7.10%) |
| R5 | No retrieved evidence | No hay documentos recuperados registrados | 85 (50.30%) |

## 5. Propuesta de acciones correctivas
La idea es realizar diferentes acciones dependiendo del problema detectado.

| Problema | Acción propuesta |
|---|---|
| No search / No evidence | Forzar búsquedas adicionales |
| All searches failed | Reformular las queries anteriores |
| Assumption keywords | Buscar evidencia que respalde las afirmaciones |
| Malformed search | Corregir el formato de la búsqueda |

