
from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('camera-feed/', views.camera_feed, name='camera_feed'),
    path('status-api/', views.status_api, name='status_api'),
]
