# NORMA ANGÉLICA SALCEDA SOLÓRZANO
# RECOMENDACIONES DE PELÍCULAS OPTIMIZADAS
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import zipfile
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Para optimizar el uso de la memoria
def optimizar_tipos_datos(df):
    """Optimiza los tipos de datos para reducir el uso de memoria"""
    # Optimizar tipos numéricos
    numericas = df.select_dtypes(include=[np.int64]).columns
    for col in numericas:
        df[col] = pd.to_numeric(df[col], downcast='integer')
    
    # Optimizar tipos float
    flotantes = df.select_dtypes(include=[np.float64]).columns
    for col in flotantes:
        df[col] = pd.to_numeric(df[col], downcast='float')
    
    return df

# Descargar y preparar el dataset con opciones de tamaño
def descargar_movielens(tamaño="25m", usar_muestra=True):
    """
    Descarga el dataset MovieLens con opción de usar muestra reducida
    tamaños disponibles: "25m" (recomendado), "20m", "latest-small"
    """
    urls = {
        "25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
        "20m": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
        "latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    }
    
    url = urls.get(tamaño, urls["25m"])
    filename = f"ml-{tamaño}.zip"
    extract_dir = f"ml-{tamaño}"
    
    Path(extract_dir).mkdir(exist_ok=True)
    
    # Verif,direc
    if os.path.exists(os.path.join(extract_dir, "ratings.csv")):
        print(f"Dataset {tamaño} ya descargado. Cargando desde disco...")
        return extract_dir, usar_muestra
    
    # Descargar el dataset
    print(f"Descargando dataset MovieLens {tamaño}...")
    response = requests.get(url, stream=True)
    with open(filename, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024*1024): 
            if chunk:
                f.write(chunk)
    
    # Extraer el archivo ZIP
    print("Extrayendo archivos...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    
    # Y se eliminaaa
    os.remove(filename)
    print(f"Descarga completada. Archivos extraídos en la carpeta {extract_dir}/")
    return extract_dir, usar_muestra

# Cargar datos con opción de muestra reducida
def cargar_datos_movielens(data_dir, usar_muestra=True, muestra_frac=0.2):
    # Cargar ratings
    print("Cargando ratings...")
    
    if usar_muestra:
        # Para ahorrar memoria, leer solo una muestra del archivo
        ratings = pd.read_csv(f'{data_dir}/ratings.csv', nrows=1000000)  # 1M de ratings máximo
    else:
        # Leer todo el archivo pero con tipos optimizados
        ratings = pd.read_csv(f'{data_dir}/ratings.csv')
        ratings = optimizar_tipos_datos(ratings)
    
    # Cargar información de películas
    print("Cargando información de películas...")
    movies = pd.read_csv(f'{data_dir}/movies.csv')
    movies = optimizar_tipos_datos(movies)
    
    # Si usamos muestra, tomar un subconjunto de usuarios y películas
    if usar_muestra:
        # Seleccionar usuarios y películas más activos para mejor calidad de recomendaciones
        usuarios_activos = ratings['userId'].value_counts().head(5000).index
        peliculas_populares = ratings['movieId'].value_counts().head(5000).index
        
        ratings = ratings[ratings['userId'].isin(usuarios_activos)]
        ratings = ratings[ratings['movieId'].isin(peliculas_populares)]
        movies = movies[movies['movieId'].isin(peliculas_populares)]
    
    print(f"Datos cargados:")
    print(f"- {len(ratings):,} ratings de {ratings['userId'].nunique():,} usuarios")
    print(f"- {len(movies):,} películas")
    
    return ratings, movies

# Crear matriz usuario-ítem optimizada para memoria
def crear_matriz_usuario_item_optimizada(ratings, movies, max_usuarios=2000, max_peliculas=2000):
    """
    Crea una matriz usuario-ítem optimizada para memoria
    seleccionando los usuarios y películas más relevantes
    """
    # Seleccionar usuarios con más ratings
    usuarios_top = ratings['userId'].value_counts().head(max_usuarios).index
    ratings = ratings[ratings['userId'].isin(usuarios_top)]
    
    # Seleccionar películas con más ratings
    peliculas_top = ratings['movieId'].value_counts().head(max_peliculas).index
    ratings = ratings[ratings['movieId'].isin(peliculas_top)]
    
    # Filtrar películas que todavía existen en nuestro dataset
    movies = movies[movies['movieId'].isin(peliculas_top)]
    
    # Crear la matriz usuario-ítem
    user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    print(f"Matriz usuario-ítem creada: {user_item_matrix.shape[0]} usuarios x {user_item_matrix.shape[1]} películas")
    
    return user_item_matrix, ratings, movies

# Sistema de recomendación optimizado para Mac
def sistema_recomendacion_mac(ratings, movies, user_id, n_recomendaciones=10):
    """
    Sistema de recomendación optimizado para equipos con recursos limitados
    """
    # Crear matriz usuario-ítem optimizada
    user_item_matrix, ratings, movies = crear_matriz_usuario_item_optimizada(ratings, movies)
    
    # Verificar que el usuario existe en nuestra matriz
    if user_id not in user_item_matrix.index:
        print(f"Usuario {user_id} no encontrado en la muestra. Usando usuario similar...")
        user_id = user_item_matrix.index[0]  # Usar el primer usuario disponible
    
    # Normalizar los ratings
    scaler = MinMaxScaler()
    user_item_matrix_scaled = scaler.fit_transform(user_item_matrix)
    
    # Aplicar SVD para reducción de dimensionalidad
    n_components = min(50, user_item_matrix.shape[1] - 1)  # Máximo 50 componentes
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    print("Aplicando SVD para reducción de dimensionalidad...")
    user_item_svd = svd.fit_transform(user_item_matrix_scaled)
    
    # Calcular similitud entre usuarios
    print("Calculando similitud entre usuarios...")
    user_similarity = cosine_similarity(user_item_svd)
    
    # Obtener recomendaciones
    recomendaciones = recomendaciones_colaborativas(user_id, user_similarity, user_item_matrix, movies, n_recomendaciones)
    
    return recomendaciones, user_similarity, user_item_matrix

# Las funciones de recomendación (q son las del código anterior)
def recomendaciones_colaborativas(user_id, user_similarity, user_item_matrix, movies, n_recomendaciones=10):
    # Obtener índices de usuarios similares
    user_idx = list(user_item_matrix.index).index(user_id)
    similar_users = np.argsort(user_similarity[user_idx])[::-1][1:11]  # Excluir el propio usuario
    
    # Películas que el usuario ya ha visto
    user_ratings = user_item_matrix.iloc[user_idx]
    watched_movies = user_ratings[user_ratings > 0].index
    
    # Calcular puntuaciones predichas para películas no vistas
    movie_scores = {}
    for movie_id in user_item_matrix.columns:
        if movie_id not in watched_movies:
            # Calcular puntuación basada en usuarios similares
            similar_users_ratings = user_item_matrix.iloc[similar_users][movie_id]
            similar_users_similarity = user_similarity[user_idx][similar_users]
            
            # Filtrar usuarios que no han calificado esta película
            valid_ratings_mask = similar_users_ratings > 0
            if np.any(valid_ratings_mask):
                valid_ratings = similar_users_ratings[valid_ratings_mask]
                valid_similarities = similar_users_similarity[valid_ratings_mask]
                
                # Calcular puntuación ponderada
                weighted_sum = np.dot(valid_ratings, valid_similarities)
                similarity_sum = np.sum(valid_similarities)
                
                if similarity_sum > 0:
                    movie_scores[movie_id] = weighted_sum / similarity_sum
    
    # Obtener las mejores recomendaciones
    recommended_movie_ids = sorted(movie_scores, key=movie_scores.get, reverse=True)[:n_recomendaciones]
    recommendations = movies[movies['movieId'].isin(recommended_movie_ids)].copy()
    
    # Añadir puntuaciones de similitud
    recommendations['score'] = recommendations['movieId'].map(movie_scores)
    
    return recommendations

# Preparar datos para el sistema basado en contenido
def preparar_similitud_contenido(movies):
    # Vectorizar los géneros de las películas
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'].fillna(''))
    
    # Calcular similitud de contenido entre películas
    content_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return content_similarity

# Función para explicar recomendaciones
def explicar_recomendacion(user_id, movie_id, user_similarity, user_item_matrix, movies, content_similarity):
    user_idx = list(user_item_matrix.index).index(user_id)
    
    # Explicación basada en filtrado colaborativo
    similar_users = np.argsort(user_similarity[user_idx])[::-1][1:6]  # Top 5 usuarios similares
    similar_users_ids = [user_item_matrix.index[i] for i in similar_users]
    
    # Verificar si estos usuarios han calificado la película
    similar_users_ratings = []
    for sim_user_id in similar_users_ids:
        rating = user_item_matrix.loc[sim_user_id, movie_id]
        if rating > 0:
            similar_users_ratings.append((sim_user_id, rating))
    
    # Explicación basada en contenido
    movie_idx = movies[movies['movieId'] == movie_id].index[0]
    movie_genres = movies.loc[movie_idx, 'genres'].split('|')
    
    # Obtener géneros preferidos del usuario
    user_ratings = user_item_matrix.iloc[user_idx]
    rated_movies = user_ratings[user_ratings > 0].index
    user_genres = []
    for movie in rated_movies:
        if movie in movies['movieId'].values:
            movie_idx = movies[movies['movieId'] == movie].index[0]
            genres = movies.loc[movie_idx, 'genres'].split('|')
            user_genres.extend(genres)
    
    from collections import Counter
    genre_counts = Counter(user_genres)
    top_genres = [genre for genre, count in genre_counts.most_common(5)]
    
    # Géneros en común
    common_genres = set(movie_genres) & set(top_genres)
    
    # Construir explicación
    explicacion = {
        'pelicula': movies[movies['movieId'] == movie_id]['title'].values[0],
        'explicacion_colaborativa': f"Usuarios similares a usted calificaron esta película positivamente." if similar_users_ratings else "Basado en patrones de usuarios con gustos similares.",
        'explicacion_contenido': f"Esta película coincide con sus géneros preferidos: {', '.join(common_genres)}." if common_genres else "Esta película expande sus intereses cinematográficos.",
        'usuarios_similares': similar_users_ratings,
        'generos_comunes': list(common_genres)
    }
    
    return explicacion

# Visualizaciones optimizadas
def visualizar_recomendaciones_opt(user_id, recomendaciones, user_item_matrix, movies):
    # Crear visualización simplificada pero efectiva
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Top Recomendaciones', 'Géneros de las Recomendaciones'),
        specs=[[{"type": "bar"}], [{"type": "pie"}]]
    )
    
    # Gráfico de barras de recomendaciones
    fig.add_trace(
        go.Bar(x=recomendaciones['title'], y=recomendaciones['score'], 
               name="Puntuación de Recomendación"),
        row=1, col=1
    )
    
    # Gráfico de géneros de las recomendaciones
    todos_generos = []
    for _, row in recomendaciones.iterrows():
        generos = row['genres'].split('|')
        todos_generos.extend(generos)
    
    from collections import Counter
    generos_count = Counter(todos_generos)
    
    fig.add_trace(
        go.Pie(labels=list(generos_count.keys()), values=list(generos_count.values()), 
               name="Distribución de géneros"),
        row=2, col=1
    )
    
    fig.update_layout(height=600, showlegend=True, 
                     title_text=f"Recomendaciones para el Usuario {user_id}")
    fig.show()

# Ejemplo de uso optimizado para mi Mac
if __name__ == "__main__":
    print("=" * 60)
    print("SISTEMA DE RECOMENDACIÓN OPTIMIZADO PARA MAC")
    print("=" * 60)
    
    # Descargar dataset más pequeño para pruebas (cambiar a "25m" después) latest-small
    data_dir, usar_muestra = descargar_movielens("latest-small", usar_muestra=True)
    
    # Cargar datos
    ratings, movies = cargar_datos_movielens(data_dir, usar_muestra)
    
    # Preparar similitud de contenido
    content_similarity = preparar_similitud_contenido(movies)
    
    # Seleccionar un usuario de ejemplo
    user_id = 2  # aqui le cambiamos para ir viendoq que onda con todos
    
    # Obtener recomendaciones
    print("\nGenerando recomendaciones...")
    recomendaciones, user_similarity, user_item_matrix = sistema_recomendacion_mac(
        ratings, movies, user_id, n_recomendaciones=8
    )
    
    # Obtener explicaciones para las recomendaciones principales
    explicaciones = []
    for _, row in recomendaciones.head(3).iterrows():
        explicacion = explicar_recomendacion(user_id, row['movieId'], user_similarity, 
                                           user_item_matrix, movies, content_similarity)
        explicaciones.append(explicacion)
    
    # Mostrar recomendaciones
    print("=" * 60)
    print(f"RECOMENDACIONES PARA EL USUARIO {user_id}")
    print("=" * 60)
    for i, (_, row) in enumerate(recomendaciones.iterrows(), 1):
        print(f"{i}. {row['title']} (Géneros: {row['genres']})")
        print(f"   Score: {row['score']:.4f}")
    
    print("\n" + "=" * 60)
    print("EXPLICACIÓN DE LAS PRINCIPALES RECOMENDACIONES")
    print("=" * 60)
    for explicacion in explicaciones:
        print(f"\nPelícula: {explicacion['pelicula']}")
        print(f"- {explicacion['explicacion_colaborativa']}")
        print(f"- {explicacion['explicacion_contenido']}")
        if explicacion['usuarios_similares']:
            print(f"- Usuarios similares a usted calificaron esta película con: {[f'Usuario {uid}: {rating}/5' for uid, rating in explicacion['usuarios_similares']]}")
    
    # Generar visualizaciones
    visualizar_recomendaciones_opt(user_id, recomendaciones, user_item_matrix, movies)
    
    print("\n" + "=" * 60)
    print("RECURSOS UTILIZADOS:")
    print("=" * 60)
    print(f"- Ratings procesados: {len(ratings):,}")
    print(f"- Películas consideradas: {len(movies):,}")
    print(f"- Usuarios en la matriz: {user_item_matrix.shape[0]}")
    print(f"- Uso de memoria optimizado para Mac")