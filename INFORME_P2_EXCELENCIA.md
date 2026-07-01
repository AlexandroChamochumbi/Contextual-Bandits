# Proyecto RL - Parte 2: Deep Reinforcement Learning para recomendacion contextual de anuncios

## 1. Resumen ejecutivo

Este proyecto extiende el baseline de la Parte 1, donde se resolvia un problema de Multi-Armed Bandit (MAB) tabular con probabilidades de click fijas por anuncio. En la Parte 2 se modela un escenario mas realista de e-commerce: la efectividad de cada anuncio depende del contexto del usuario que llega en cada ronda.

La principal contribucion tecnica es un **Neural Contextual Bandit** implementado en PyTorch. El agente recibe un vector de estado con informacion demografica, temporal, conductual, de dispositivo y categoria de interes. La red neuronal predice el CTR esperado de cada anuncio y selecciona una accion mediante una politica epsilon-greedy con decaimiento y una aproximacion de incertidumbre con Monte Carlo Dropout.

La comparacion experimental muestra que el agente contextual aprende a personalizar recomendaciones y supera a los baselines no contextuales:

| Agente | Recompensa acumulada media | Regret contextual medio | CTR medio | Eficiencia vs oracle |
|---|---:|---:|---:|---:|
| NeuralContextualBandit | 217.667 | 186.999 | 0.2721 | 0.5226 |
| FixedBestGlobal(ad=5) | 173.333 | 232.855 | 0.2167 | 0.4162 |
| TabularEpsilonGreedy(eps=0.1) | 143.667 | 267.269 | 0.1796 | 0.3449 |
| Random | 136.667 | 267.820 | 0.1708 | 0.3281 |

En la corrida validada incluida en `results/`, el Neural Contextual Bandit obtiene:

- **+51.5% de recompensa acumulada** frente al epsilon-greedy tabular.
- **30.0% de reduccion de regret contextual** frente al epsilon-greedy tabular.
- **+51.5% de mejora en CTR** frente al epsilon-greedy tabular.

Estos resultados no se deben a que el agente conozca la funcion real de click. La funcion verdadera solo se usa para evaluar el regret esperado contra el oracle contextual. Durante entrenamiento, el agente observa exclusivamente triples de experiencia `(contexto, accion, recompensa)`.

## 2. Relacion con la Parte 1

En la Parte 1 se implemento un entorno `BernoulliMAB` con un vector fijo:

```text
probs = [0.10, 0.15, 0.25, 0.35, 0.45]
```

Por tanto, cada anuncio tenia una probabilidad de click constante. Bajo ese supuesto, estrategias tabulares como Random, epsilon-greedy y UCB son razonables porque solo necesitan estimar una media por brazo:

```math
Q(a) \approx E[R | A=a]
```

El problema de la Parte 1 es que ese modelo no personaliza. En un e-commerce real, un anuncio de gaming puede funcionar muy bien para usuarios jovenes en movil durante la noche, pero mal para usuarios mayores interesados en hogar. Si el agente aprende una sola media global por anuncio, mezcla segmentos incompatibles y pierde informacion.

La Parte 2 reemplaza:

```math
P(R=1 | A=a)
```

por:

```math
P(R=1 | S=s, A=a)
```

Ese cambio transforma el problema en un **contextual bandit**: no hay una secuencia larga de estados dependientes de la accion como en un MDP clasico, pero si existe un estado observable que condiciona la recompensa inmediata.

## 3. Modelado avanzado del MDP contextual

### 3.1 Formulacion formal

Definimos el problema como una tupla:

```math
\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{R}, P, \rho)
```

donde:

- `S` es el espacio de contextos de usuario.
- `A` es el conjunto discreto de anuncios disponibles.
- `R` es la recompensa binaria por click.
- `P(R | S,A)` es la funcion estocastica de recompensa.
- `rho(S)` es la distribucion generadora de usuarios.

Como es un bandit contextual, la transicion no depende de la accion:

```math
s_{t+1} \sim \rho(S)
```

Esto representa trafico entrante de usuarios independientes. La accion actual afecta el click actual, no la identidad del siguiente usuario.

### 3.2 Estados

El archivo `env/contextual_env.py` define un vector de 16 features:

```text
[
  age_norm,
  income_norm,
  loyalty,
  recency,
  hour_sin,
  hour_cos,
  is_weekend,
  device_desktop,
  device_mobile,
  device_tablet,
  cat_electronics,
  cat_fashion,
  cat_home,
  cat_sports,
  cat_beauty,
  cat_gaming
]
```

Justificacion de las features:

- **Edad normalizada**: aproxima diferencias de preferencias por ciclo de vida.
- **Ingreso estimado**: permite diferenciar anuncios premium de promociones.
- **Fidelidad**: usuarios recurrentes pueden responder mejor a bundles o cross-selling.
- **Recencia**: usuarios que visitaron recientemente suelen tener mayor intencion de compra.
- **Hora del dia como seno/coseno**: evita tratar 23:00 y 00:00 como horarios lejanos.
- **Fin de semana**: captura cambios de comportamiento de ocio y compra.
- **Dispositivo**: movil, desktop y tablet tienen patrones de conversion distintos.
- **Categoria de interes previa**: simula historial de navegacion o categoria dominante.

El estado es continuo y multidimensional. Esto es importante porque vuelve ineficiente una tabla: discretizar edad, ingreso, hora, dispositivo y categoria produciria una explosion combinatoria de segmentos.

### 3.3 Acciones

Las acciones son seis anuncios:

| Accion | Anuncio | Categoria objetivo |
|---:|---|---|
| 0 | Premium Electronics | electronics |
| 1 | Fashion Flash Sale | fashion |
| 2 | Smart Home Bundle | home |
| 3 | Sports Performance | sports |
| 4 | Beauty Care | beauty |
| 5 | Gaming Weekend Deal | gaming |

Cada anuncio tiene un perfil latente con afinidad por categoria, edad, ingreso, dispositivo, fidelidad, recencia, noche y fin de semana.

### 3.4 Recompensa

La recompensa es binaria:

```math
R_t =
\begin{cases}
1, & \text{si el usuario hace click} \\
0, & \text{si no hace click}
\end{cases}
```

La probabilidad de click depende del contexto:

```math
R_t \sim Bernoulli(p_a(s_t))
```

La funcion oculta del entorno usa una composicion no lineal:

```math
p_a(s) = \sigma(
  b_a
  + f_{categoria}(s,a)
  + f_{edad}(s,a)
  + f_{ingreso}(s,a)
  + f_{dispositivo}(s,a)
  + f_{conducta}(s,a)
  + f_{tiempo}(s,a)
  + f_{interacciones}(s,a)
)
```

La recompensa binaria es adecuada para CTR porque el click es el evento primario de interes en recomendacion de anuncios. Tambien mantiene compatibilidad directa con el Proyecto 1, donde la recompensa de cada brazo era Bernoulli.

## 4. Arquitectura y enfoque del agente

### 4.1 Neural Contextual Bandit

El agente principal esta en `agents/neural_bandit.py`. Su red neuronal recibe el contexto `s` y produce un logit por accion:

```math
f_\theta(s) = [z_0, z_1, ..., z_{K-1}]
```

El CTR estimado por anuncio es:

```math
\hat{p}_\theta(click | s,a) = \sigma(z_a)
```

Arquitectura implementada:

```text
Input: 16 features
Linear(16 -> 128)
LayerNorm(128)
ReLU
Dropout(0.10)
Linear(128 -> 64)
LayerNorm(64)
ReLU
Dropout(0.10)
Linear(64 -> 6)
Output: 6 logits, uno por anuncio
```

Esta arquitectura es apropiada porque:

- Comparte representacion entre anuncios.
- Permite aprender interacciones no lineales entre contexto y accion.
- Generaliza entre usuarios similares.
- Evita mantener una tabla separada para cada combinacion posible de features.

### 4.2 Funcion de perdida

En bandits solo se observa la recompensa de la accion elegida. Por eso no se entrena la red contra todos los anuncios, sino solo contra el logit de la accion tomada:

```math
\mathcal{L}(\theta) =
BCEWithLogitsLoss(z_{a_t}, r_t)
```

Esto respeta la naturaleza de retroalimentacion parcial:

- Si se eligio el anuncio 3, se observa si hubo click en el anuncio 3.
- No se observa que habria pasado con los anuncios 0, 1, 2, 4 o 5.

### 4.3 Replay Buffer

El agente almacena experiencias:

```text
(contexto, accion, recompensa)
```

en un `ReplayBuffer`. En cada actualizacion toma minibatches aleatorios y entrena la red.

Ventajas:

- Rompe correlaciones temporales.
- Reutiliza experiencias pasadas.
- Reduce varianza del gradiente.
- Permite que el agente siga aprendiendo incluso cuando la politica cambia.

### 4.4 Exploracion vs explotacion

Se usa una politica epsilon-greedy con decaimiento:

```math
\epsilon_t = \max(\epsilon_{min}, \epsilon_0 \lambda^t)
```

con valores por defecto:

```text
epsilon_start = 0.60
epsilon_end = 0.03
epsilon_decay = 0.9975
```

Al inicio el agente explora mucho porque la red no tiene informacion confiable. Conforme acumula datos, reduce exploracion y explota los CTRs aprendidos.

Adicionalmente, cuando no explora al azar, usa Monte Carlo Dropout como aproximacion de incertidumbre:

```math
score_a(s) = E[\hat{p}_a(s)] + \beta Std[\hat{p}_a(s)]
```

Esto favorece anuncios con alto CTR esperado o alta incertidumbre, dando una forma practica de exploracion dirigida.

## 5. Baselines comparados

El script `main_experiments.py` compara cuatro politicas bajo el mismo entorno contextual:

### 5.1 Random

Selecciona anuncios uniformemente:

```math
\pi(a|s) = \frac{1}{K}
```

Sirve como piso experimental.

### 5.2 FixedBestGlobal

Estima offline el anuncio con mejor CTR promedio global y lo muestra siempre. Es mas fuerte que Random, pero no personaliza:

```math
a^*_{global} = \arg\max_a E_{s \sim \rho}[p_a(s)]
```

### 5.3 Tabular Epsilon-Greedy

Recrea el enfoque de la Parte 1 ignorando el contexto:

```math
Q(a) \leftarrow Q(a) + \frac{r - Q(a)}{N(a)}
```

Aunque se ejecuta en el nuevo entorno, no usa `s_t`. Esto permite demostrar la limitacion central del MAB tabular: aprende el mejor anuncio promedio, no el mejor anuncio por usuario.

### 5.4 NeuralContextualBandit

Usa `s_t` para estimar:

```math
\hat{p}_\theta(click|s_t,a)
```

y seleccionar anuncios adaptados al usuario.

## 6. Metricas de comparacion

### 6.1 Recompensa acumulada

```math
\sum_{t=1}^{T} r_t
```

Mide clicks obtenidos.

### 6.2 CTR acumulado

```math
CTR_T = \frac{1}{T}\sum_{t=1}^{T} r_t
```

Representa la tasa empirica de clicks.

### 6.3 Regret esperado contextual

En P1 el regret usaba el mejor brazo fijo:

```math
p^* - r_t
```

En P2 el optimo cambia con cada usuario. Por tanto, la metrica correcta es:

```math
Regret_t =
\max_{a \in A} p_a(s_t) - p_{a_t}(s_t)
```

y el regret acumulado:

```math
Regret(T) =
\sum_{t=1}^{T}
\left[
\max_{a \in A} p_a(s_t) - p_{a_t}(s_t)
\right]
```

Esta es la metrica clave, porque compara cada decision contra el anuncio ideal para ese usuario especifico.

### 6.4 Eficiencia frente al oracle

```math
Efficiency =
\frac{CTR_{agente}}{CTR_{oracle}}
```

donde:

```math
CTR_{oracle} =
\frac{1}{T}\sum_{t=1}^{T} \max_a p_a(s_t)
```

El oracle no es un agente desplegable porque conoce la funcion real oculta, pero sirve como limite superior.

## 7. Resultados experimentales

La corrida incluida se ejecuto con:

```text
n_rounds = 800
n_seeds = 3
prior_samples = 2000
output_dir = results
```

Resumen generado en `results/summary.csv`:

| Agente | Recompensa acumulada media | Desv. recompensa | Regret contextual medio | Desv. regret | CTR medio | CTR oracle | Eficiencia |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeuralContextualBandit | 217.667 | 12.662 | 186.999 | 17.056 | 0.2721 | 0.5206 | 0.5226 |
| FixedBestGlobal(ad=5) | 173.333 | 11.060 | 232.855 | 5.793 | 0.2167 | 0.5206 | 0.4162 |
| TabularEpsilonGreedy(eps=0.1) | 143.667 | 23.502 | 267.269 | 17.269 | 0.1796 | 0.5206 | 0.3449 |
| Random | 136.667 | 2.887 | 267.820 | 4.592 | 0.1708 | 0.5206 | 0.3281 |

Comparacion principal contra el baseline epsilon-greedy tabular:

| Metrica | Mejora del Neural Bandit |
|---|---:|
| Recompensa acumulada | +51.51% |
| Reduccion de regret | +30.03% |
| CTR | +51.50% |

## 8. Analisis profundo

### 8.1 Por que el agente contextual supera al MAB tabular

El epsilon-greedy tabular estima una media global por anuncio:

```math
Q(a) \approx E_s[p_a(s)]
```

Esto es insuficiente porque dos usuarios con contextos distintos pueden tener anuncios optimos distintos:

```math
\arg\max_a p_a(s_i) \ne \arg\max_a p_a(s_j)
```

Por ejemplo:

- Usuario joven, movil, noche, gaming: probablemente conviene `Gaming Weekend Deal`.
- Usuario adulto, desktop, alto ingreso, electronics: probablemente conviene `Premium Electronics`.
- Usuario recurrente, categoria home, fin de semana: puede convenir `Smart Home Bundle`.

Un MAB sin contexto no puede representar esas diferencias. Aprende una recomendacion promedio, que puede ser razonable para el usuario promedio pero suboptima para muchos segmentos.

### 8.2 Personalizacion aprendida

El grafico `results/neural_policy_by_category.png` muestra la distribucion de anuncios elegidos por categoria de interes. Este grafico es importante para defensa porque evidencia personalizacion: el agente no converge simplemente al mismo anuncio global, sino que cambia su politica segun la categoria del usuario.

La personalizacion aparece porque la red aprende una funcion:

```math
f_\theta: S \rightarrow R^{|A|}
```

En lugar de almacenar un escalar por anuncio, aprende una superficie de decision sobre el espacio de usuarios.

### 8.3 Generalizacion en espacio de estados ampliado

Si se quisiera resolver este problema con una tabla, habria que discretizar:

- edad,
- ingreso,
- fidelidad,
- recencia,
- hora,
- fin de semana,
- dispositivo,
- categoria.

Incluso con discretizaciones pequenas el numero de combinaciones seria alto. Por ejemplo:

```text
5 bins edad x 5 bins ingreso x 5 bins fidelidad x 5 bins recencia
x 6 franjas horarias x 2 fin de semana x 3 dispositivos x 6 categorias
= 135000 estados discretos
```

Con 6 acciones, la tabla tendria 810000 estimaciones. Muchas celdas recibirian pocos datos, aumentando varianza y ralentizando aprendizaje.

La red neuronal evita esto compartiendo parametros. Si aprende que usuarios moviles nocturnos responden bien a promociones rapidas, puede transferir ese patron entre categorias o segmentos similares.

### 8.4 Interpretacion del regret

El regret del Neural Bandit sigue siendo positivo porque:

- Hay exploracion deliberada.
- La recompensa es estocastica.
- La red no observa contrafactuales.
- El entorno contiene interacciones no lineales.

Sin embargo, el regret acumulado es menor que en los baselines. Esto significa que, ronda a ronda, sus decisiones se acercan mas al anuncio contextual optimo.

### 8.5 Comparacion conceptual con UCB de la Parte 1

UCB tabular funciona bien cuando cada brazo tiene una media fija. En este proyecto, la incertidumbre no esta solo en "que anuncio es mejor en promedio", sino en "que anuncio es mejor para este usuario".

Una extension teorica posible seria NeuralUCB o Thompson Sampling con redes bayesianas. En este proyecto se adopta una solucion pragmaticamente robusta:

- epsilon decay para exploracion global,
- Monte Carlo Dropout para exploracion por incertidumbre,
- replay buffer para aprendizaje estable.

## 9. Estructura de archivos

```text
ProyectoRL/
├── agents/
│   ├── __init__.py
│   └── neural_bandit.py
├── env/
│   ├── __init__.py
│   └── contextual_env.py
├── utils/
│   ├── __init__.py
│   ├── metrics.py
│   └── plotting.py
├── results/
│   ├── summary.csv
│   ├── all_runs.csv
│   ├── cumulative_reward.png
│   ├── cumulative_expected_regret.png
│   ├── rolling_ctr.png
│   ├── neural_policy_by_category.png
│   └── neural_vs_tabular_improvement.csv
├── main_experiments.py
├── requirements.txt
└── INFORME_P2_EXCELENCIA.md
```

## 10. Instrucciones de ejecucion

### 10.1 Instalar dependencias

Desde PowerShell:

```powershell
cd C:\Users\USER\Documents\ProyectoRL
python -m pip install -r requirements.txt
```

### 10.2 Ejecutar una prueba rapida

```powershell
python main_experiments.py --n-rounds 200 --n-seeds 2 --prior-samples 1000 --output-dir results\quick_test
```

Esta corrida sirve para verificar que todo funciona.

### 10.3 Ejecutar experimento validado

```powershell
python main_experiments.py --n-rounds 800 --n-seeds 3 --prior-samples 2000 --output-dir results
```

Esta es la configuracion usada para los resultados incluidos en el informe.

### 10.4 Ejecutar experimento mas robusto para entrega final

Si hay tiempo disponible, se recomienda:

```powershell
python main_experiments.py --n-rounds 3000 --n-seeds 10 --prior-samples 12000 --output-dir results
```

Esto reduce varianza estadistica y produce curvas mas suaves.

### 10.5 Generar evidencia para screen recording

Para grabar la grafica dinamica en vivo:

```powershell
python main_experiments.py --n-rounds 1000 --n-seeds 1 --prior-samples 2000 --output-dir results\live_demo --live-plot --live-interval 25
```

Guion sugerido para la defensa:

1. Mostrar que el script imprime el progreso por agente y semilla.
2. Mostrar la ventana live plot con el CTR acumulado.
3. Explicar que al principio el Neural Bandit explora mas.
4. Explicar que con mas historial la red aprende patrones contextuales.
5. Abrir `results\live_demo\rolling_ctr.png` y `results\live_demo\cumulative_expected_regret.png`.

## 11. Como defender el proyecto

Puntos clave para exposicion:

- La Parte 1 resolvia `P(click | anuncio)`.
- La Parte 2 resuelve `P(click | usuario, anuncio)`.
- La recompensa sigue siendo Bernoulli, por compatibilidad con CTR.
- El regret ahora debe ser contextual, porque el anuncio optimo cambia con cada usuario.
- El Neural Bandit no necesita discretizar el estado.
- La red generaliza entre usuarios similares.
- Los baselines no contextuales aprenden recomendaciones promedio.
- La mejora se observa en recompensa, CTR y regret.

Respuesta corta ante la pregunta "por que Deep RL si es un bandit":

> Es un contextual bandit, una forma de aprendizaje por refuerzo sin transiciones accion-dependientes. La parte deep aparece en la aproximacion neuronal de la funcion de valor inmediata `P(click|s,a)`, necesaria porque el espacio de estados es continuo y de alta dimension.

Respuesta corta ante la pregunta "por que no basta epsilon-greedy":

> Epsilon-greedy tabular solo estima una media global por anuncio. En este entorno, el mejor anuncio depende del usuario. Por eso epsilon-greedy puede aprender el mejor anuncio promedio, pero no personalizar.

## 12. Limitaciones y mejoras futuras

Limitaciones:

- El entorno es simulado, no usa logs reales de e-commerce.
- No hay efectos de largo plazo como fatiga publicitaria o conversion posterior.
- El agente no implementa contrafactual learning con propensities.
- Monte Carlo Dropout es una aproximacion simple de incertidumbre.

Mejoras futuras:

- Implementar NeuralUCB.
- Implementar Thompson Sampling contextual.
- Agregar presupuesto por campaña.
- Modelar conversion monetaria y no solo click.
- Incluir fairness constraints para evitar sesgos por segmentos.
- Evaluar con off-policy evaluation si se cuenta con datos historicos.

## 13. Conclusion

El Proyecto 2 logra una mejora sustancial respecto al baseline de la Parte 1 porque introduce contexto y una funcion de aproximacion neuronal. El resultado ya no es una politica que busca el mejor anuncio promedio, sino un sistema que adapta recomendaciones a perfiles de usuario.

Academicamente, el proyecto cumple los criterios centrales:

- Define formalmente estados, acciones y recompensas.
- Implementa un entorno contextual no trivial.
- Usa Deep Learning para aproximar CTR.
- Incluye replay buffer y exploracion con decaimiento.
- Compara contra baselines justos.
- Mide regret contextual matematicamente correcto.
- Genera evidencia reproducible en CSV y graficos.

La conclusion empirica es clara: en un sistema de soporte a decisiones para e-commerce, incorporar contexto permite reducir regret y aumentar CTR frente a estrategias tabulares sin personalizacion.
