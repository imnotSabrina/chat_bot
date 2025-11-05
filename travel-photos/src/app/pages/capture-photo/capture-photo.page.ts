import { Component, OnInit } from '@angular/core';
import { Camera, CameraResultType, CameraSource } from '@capacitor/camera';
import { Geolocation } from '@capacitor/geolocation';
import { PhotoStorageService, TravelPhoto } from '../../services/photo-storage';
import { AlertController, LoadingController, ToastController } from '@ionic/angular';
import { Router } from '@angular/router';

@Component({
  selector: 'app-capture-photo',
  templateUrl: './capture-photo.page.html',
  styleUrls: ['./capture-photo.page.scss'],
  standalone: false
})
export class CapturePhotoPage implements OnInit {
  capturedPhoto: string | null = null;
  currentLocation: { latitude: number; longitude: number } | null = null;
  locationName: string = '';

  constructor(
    private photoStorage: PhotoStorageService,
    private alertController: AlertController,
    private loadingController: LoadingController,
    private toastController: ToastController,
    private router: Router
  ) { }

  ngOnInit() {
    this.getCurrentLocation();
  }

  // Obter localização atual
  async getCurrentLocation() {
    try {
      const coordinates = await Geolocation.getCurrentPosition();
      this.currentLocation = {
        latitude: coordinates.coords.latitude,
        longitude: coordinates.coords.longitude
      };
    } catch (error) {
      console.error('Erro ao obter localização:', error);
      this.showToast('Não foi possível obter a localização', 'warning');
    }
  }

  // Capturar foto da câmera
  async takePhoto() {
    try {
      const image = await Camera.getPhoto({
        quality: 90,
        allowEditing: false,
        resultType: CameraResultType.DataUrl,
        source: CameraSource.Camera
      });

      this.capturedPhoto = image.dataUrl || null;
      
      // Atualizar localização ao tirar foto
      await this.getCurrentLocation();
      
      this.showToast('Foto capturada! Adicione um nome ao local.', 'success');
    } catch (error) {
      console.error('Erro ao capturar foto:', error);
      this.showToast('Erro ao capturar foto', 'danger');
    }
  }

  // Selecionar foto da galeria
  async selectFromGallery() {
    try {
      const image = await Camera.getPhoto({
        quality: 90,
        allowEditing: false,
        resultType: CameraResultType.DataUrl,
        source: CameraSource.Photos
      });

      this.capturedPhoto = image.dataUrl || null;
      
      // Atualizar localização
      await this.getCurrentLocation();
      
      this.showToast('Foto selecionada! Adicione um nome ao local.', 'success');
    } catch (error) {
      console.error('Erro ao selecionar foto:', error);
    }
  }

  // Salvar foto com localização
  async savePhoto() {
    if (!this.capturedPhoto) {
      this.showToast('Capture uma foto primeiro!', 'warning');
      return;
    }

    if (!this.currentLocation) {
      this.showToast('Aguardando localização...', 'warning');
      await this.getCurrentLocation();
      if (!this.currentLocation) {
        this.showToast('Não foi possível obter a localização', 'danger');
        return;
      }
    }

    const loading = await this.loadingController.create({
      message: 'Salvando foto...'
    });
    await loading.present();

    try {
      const photo: TravelPhoto = {
        id: Date.now().toString(),
        photoUrl: this.capturedPhoto,
        latitude: this.currentLocation.latitude,
        longitude: this.currentLocation.longitude,
        timestamp: new Date(),
        locationName: this.locationName || 'Local sem nome'
      };

      this.photoStorage.savePhoto(photo);
      
      await loading.dismiss();
      this.showToast('Foto salva com sucesso!', 'success');
      
      // Limpar formulário
      this.capturedPhoto = null;
      this.locationName = '';
      
      // Navegar para a lista de localizações
      this.router.navigate(['/locations']);
    } catch (error) {
      await loading.dismiss();
      console.error('Erro ao salvar foto:', error);
      this.showToast('Erro ao salvar foto', 'danger');
    }
  }

  // Descartar foto
  discardPhoto() {
    this.capturedPhoto = null;
    this.locationName = '';
    this.showToast('Foto descartada', 'medium');
  }

  // Mostrar toast
  async showToast(message: string, color: string) {
    const toast = await this.toastController.create({
      message,
      duration: 2000,
      color,
      position: 'bottom'
    });
    await toast.present();
  }
}
