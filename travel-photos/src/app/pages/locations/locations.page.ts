import { Component, OnInit } from '@angular/core';
import { PhotoStorageService, TravelPhoto } from '../../services/photo-storage';
import { AlertController, ModalController } from '@ionic/angular';

@Component({
  selector: 'app-locations',
  templateUrl: './locations.page.html',
  styleUrls: ['./locations.page.scss'],
  standalone: false
})
export class LocationsPage implements OnInit {
  locations: Array<{latitude: number, longitude: number, count: number, photos: TravelPhoto[]}> = [];
  allPhotos: TravelPhoto[] = [];
  selectedLocation: any = null;

  constructor(
    private photoStorage: PhotoStorageService,
    private alertController: AlertController
  ) { }

  ngOnInit() {
    this.loadLocations();
  }

  ionViewWillEnter() {
    this.loadLocations();
  }

  loadLocations() {
    this.locations = this.photoStorage.getUniqueLocations();
    this.allPhotos = this.photoStorage.getAllPhotos();
  }

  // Selecionar localização para ver detalhes
  selectLocation(location: any) {
    this.selectedLocation = location;
  }

  // Voltar para lista
  backToList() {
    this.selectedLocation = null;
  }

  // Abrir no Google Maps
  openInMaps(latitude: number, longitude: number) {
    const url = `https://www.google.com/maps?q=${latitude},${longitude}`;
    window.open(url, '_blank');
  }

  // Deletar foto
  async deletePhoto(photo: TravelPhoto) {
    const alert = await this.alertController.create({
      header: 'Confirmar exclusão',
      message: 'Deseja realmente excluir esta foto?',
      buttons: [
        {
          text: 'Cancelar',
          role: 'cancel'
        },
        {
          text: 'Excluir',
          role: 'destructive',
          handler: () => {
            this.photoStorage.deletePhoto(photo.id);
            this.loadLocations();
            if (this.selectedLocation) {
              // Atualizar localização selecionada
              const updatedLocation = this.locations.find(
                loc => loc.latitude === this.selectedLocation.latitude && 
                       loc.longitude === this.selectedLocation.longitude
              );
              if (updatedLocation && updatedLocation.photos.length > 0) {
                this.selectedLocation = updatedLocation;
              } else {
                this.selectedLocation = null;
              }
            }
          }
        }
      ]
    });

    await alert.present();
  }

  // Limpar todas as fotos
  async clearAllPhotos() {
    const alert = await this.alertController.create({
      header: 'Limpar tudo',
      message: 'Deseja excluir TODAS as fotos e localizações? Esta ação não pode ser desfeita.',
      buttons: [
        {
          text: 'Cancelar',
          role: 'cancel'
        },
        {
          text: 'Excluir Tudo',
          role: 'destructive',
          handler: () => {
            this.photoStorage.clearAll();
            this.loadLocations();
            this.selectedLocation = null;
          }
        }
      ]
    });

    await alert.present();
  }

  // Formatar data
  formatDate(date: Date): string {
    return new Date(date).toLocaleDateString('pt-BR', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  }
}
